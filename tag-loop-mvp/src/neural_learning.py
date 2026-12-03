"""Per-knowledge-base neural adapters over a frozen Chinese encoder."""

from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path
import threading
from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.linear_model import SGDClassifier


def _domain_key(domain: str) -> str:
    return hashlib.sha256(domain.encode("utf-8")).hexdigest()[:16]


def _sample_key(text: str, label: str) -> str:
    return hashlib.sha256(
        f"{label}\n{text}".encode("utf-8")
    ).hexdigest()[:20]


class NeuralKnowledgeLearner:
    """Fine-tune only small per-domain heads; never retrain the encoder."""

    def __init__(
        self,
        adapter_dir: Path,
        encoder,
        encoder_id: str = "bge-base-zh-768",
    ):
        self.adapter_dir = Path(adapter_dir)
        self.adapter_dir.mkdir(parents=True, exist_ok=True)
        self.encoder = encoder
        self.encoder_id = encoder_id
        self.lock = threading.RLock()
        self._adapters: dict[str, dict] = {}

    def _path(self, domain: str) -> Path:
        return self.adapter_dir / f"{_domain_key(domain)}.joblib"

    def _new_adapter(self, domain: str) -> dict:
        return {
            "domain": domain,
            "vectors": np.empty((0, 0), dtype="float32"),
            "labels": [],
            "classifier": None,
            "classes": [],
            "sample_hashes": [],
            "encoder_id": self.encoder_id,
            "embedding_dim": 0,
            "last_encoded": 0,
            "last_skipped": 0,
            "updates": 0,
            "samples_seen": 0,
            "updated_at": None,
        }

    def _load(self, domain: str) -> dict:
        if domain in self._adapters:
            return self._adapters[domain]
        path = self._path(domain)
        if path.exists():
            try:
                adapter = joblib.load(path)
                adapter.setdefault("domain", domain)
                adapter.setdefault("labels", [])
                adapter.setdefault("vectors", np.empty((0, 0), dtype="float32"))
                adapter.setdefault("classifier", None)
                adapter.setdefault("classes", [])
                adapter.setdefault("sample_hashes", [])
                adapter.setdefault("encoder_id", self.encoder_id)
                adapter.setdefault("embedding_dim", 0)
                adapter.setdefault("last_encoded", 0)
                adapter.setdefault("last_skipped", 0)
                adapter.setdefault("updates", 0)
                adapter.setdefault("samples_seen", 0)
                adapter.setdefault("updated_at", None)
            except Exception:
                adapter = self._new_adapter(domain)
        else:
            adapter = self._new_adapter(domain)
        self._adapters[domain] = adapter
        return adapter

    def _assert_compatible(self, adapter: dict) -> None:
        stored = adapter.get("encoder_id")
        if stored and stored != self.encoder_id:
            raise ValueError(
                f"知识库适配器编码器不匹配：{stored} != {self.encoder_id}"
            )

    def _save(self, adapter: dict) -> None:
        joblib.dump(adapter, self._path(adapter["domain"]))

    @staticmethod
    def _sample_weights(labels: list[str]) -> np.ndarray:
        counts = Counter(labels)
        return np.asarray(
            [
                max(1.0, len(labels) / (len(counts) * counts[label]))
                for label in labels
            ],
            dtype="float32",
        )

    def _fit_classifier(
        self,
        vectors: np.ndarray,
        labels: list[str],
        epochs: int = 12,
    ) -> tuple[SGDClassifier | None, list[str]]:
        classes = sorted(set(labels))
        if len(classes) < 2 or len(labels) < 4:
            return None, classes
        classifier = SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=1e-4,
            learning_rate="optimal",
            random_state=42,
        )
        targets = np.asarray(labels)
        weights = self._sample_weights(labels)
        for _ in range(max(1, epochs)):
            classifier.partial_fit(
                vectors,
                targets,
                classes=np.asarray(classes),
                sample_weight=weights,
            )
        return classifier, classes

    @staticmethod
    def _prototype_scores(
        vector: np.ndarray,
        vectors: np.ndarray,
        labels: list[str],
    ) -> dict[str, float]:
        if not labels:
            return {}
        similarities = {}
        for label in sorted(set(labels)):
            class_vectors = vectors[np.asarray(labels) == label]
            centroid = class_vectors.mean(axis=0)
            norm = float(np.linalg.norm(centroid))
            if norm:
                centroid = centroid / norm
            similarities[label] = float(np.dot(vector, centroid))
        values = np.asarray(list(similarities.values()), dtype="float32")
        values = np.exp((values - values.max()) * 8.0)
        values = values / max(float(values.sum()), 1e-9)
        return {
            label: float(value)
            for label, value in zip(similarities, values)
        }

    def _predict_vector(self, adapter: dict, vector: np.ndarray) -> dict:
        self._assert_compatible(adapter)
        labels = adapter["labels"]
        vectors = adapter["vectors"]
        if not labels:
            raise ValueError("该知识库还没有可训练的神经适配器")
        prototype = self._prototype_scores(vector, vectors, labels)
        classifier = adapter.get("classifier")
        if classifier is not None:
            model_probs = {
                str(label): float(probability)
                for label, probability in zip(
                    classifier.classes_,
                    classifier.predict_proba(vector.reshape(1, -1))[0],
                )
            }
            probabilities = {
                label: 0.68 * model_probs.get(label, 0.0)
                + 0.32 * prototype.get(label, 0.0)
                for label in set(model_probs) | set(prototype)
            }
        else:
            probabilities = prototype
        total = sum(probabilities.values())
        probabilities = {
            label: value / max(total, 1e-9)
            for label, value in probabilities.items()
        }
        label = max(probabilities, key=probabilities.get)
        return {
            "label": label,
            "confidence": probabilities[label],
            "probabilities": probabilities,
        }

    def ready(self, domain: str) -> bool:
        with self.lock:
            if self.encoder is None:
                return False
            adapter = self._load(domain)
            return bool(adapter["labels"]) and adapter.get("encoder_id") == self.encoder_id

    def domain_status(self, domain: str) -> dict:
        with self.lock:
            adapter = self._load(domain)
            return {
                "domain": domain,
                "available": bool(adapter["labels"]),
                "samples_seen": adapter["samples_seen"],
                "classes": list(adapter["classes"]),
                "encoder_id": adapter.get("encoder_id"),
                "embedding_dim": adapter.get("embedding_dim", 0),
                "learned_samples": len(adapter.get("sample_hashes", [])),
                "last_encoded": adapter.get("last_encoded", 0),
                "last_skipped": adapter.get("last_skipped", 0),
                "updates": adapter["updates"],
                "updated_at": adapter["updated_at"],
            }

    def fit_domain(
        self,
        domain: str,
        samples: list[tuple[str, str]],
    ) -> dict:
        if self.encoder is None:
            raise ValueError("BGE 向量服务不可用，请启动服务后重试训练")
        usable = [
            (text, label)
            for text, label in samples
            if text.strip() and label
        ]
        if not usable:
            raise ValueError("没有可用于神经适配器训练的数据")
        vectors = np.asarray(
            self.encoder([text for text, _ in usable]),
            dtype="float32",
        )
        labels = [label for _, label in usable]
        sample_hashes = [
            _sample_key(text, label) for text, label in usable
        ]
        with self.lock:
            adapter = self._new_adapter(domain)
            adapter["vectors"] = vectors[-2000:]
            adapter["labels"] = labels[-2000:]
            adapter["sample_hashes"] = sample_hashes[-2000:]
            adapter["embedding_dim"] = int(vectors.shape[1])
            classifier, classes = self._fit_classifier(vectors, labels)
            adapter["classifier"] = classifier
            adapter["classes"] = classes
            adapter["updates"] = 1
            adapter["samples_seen"] = len(usable)
            adapter["last_encoded"] = len(usable)
            adapter["last_skipped"] = 0
            adapter["updated_at"] = datetime.now(timezone.utc).isoformat(
                timespec="seconds"
            )
            self._adapters[domain] = adapter
            self._save(adapter)
            return self.domain_status(domain)

    def _apply_batch(
        self,
        adapter: dict,
        texts: list[str],
        labels: list[str],
        vectors: np.ndarray,
        sample_hashes: list[str],
    ) -> None:
        self._assert_compatible(adapter)
        current_vectors = adapter["vectors"]
        if current_vectors.size == 0:
            current_vectors = vectors
        else:
            current_vectors = np.vstack([current_vectors, vectors])
        all_labels = list(adapter["labels"]) + labels
        adapter["vectors"] = current_vectors[-2000:]
        adapter["labels"] = all_labels[-2000:]
        adapter["sample_hashes"] = (
            list(adapter["sample_hashes"]) + sample_hashes
        )[-2000:]
        adapter["embedding_dim"] = int(current_vectors.shape[1])

        classifier = adapter.get("classifier")
        classes = list(adapter.get("classes") or [])
        if classifier is not None and set(labels).issubset(set(classes)):
            counts = Counter(adapter["labels"])
            total = len(adapter["labels"])
            for vector, label in zip(vectors, labels):
                weight = max(
                    1.0,
                    total / (len(classes) * counts[label]),
                )
                classifier.partial_fit(
                    vector.reshape(1, -1),
                    np.asarray([label]),
                    classes=np.asarray(classes),
                    sample_weight=np.asarray([weight], dtype="float32"),
                )
        else:
            classifier, classes = self._fit_classifier(
                adapter["vectors"],
                adapter["labels"],
            )
            adapter["classifier"] = classifier
            adapter["classes"] = classes
        adapter["updates"] = (
            int(adapter.get("updates") or 0) + len(labels)
        )
        adapter["samples_seen"] = len(adapter["labels"])
        adapter["last_encoded"] = len(labels)
        adapter["last_skipped"] = 0
        adapter["updated_at"] = datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        )
        self._save(adapter)

    def learn(self, domain: str, text: str, label: str) -> dict:
        if self.encoder is None:
            return {"available": False, "skipped": True, "reason": "BGE 服务不可用，审核样本已保存"}
        if not text.strip() or not label:
            raise ValueError("学习样本和标签不能为空")
        sample_hash = _sample_key(text, label)
        with self.lock:
            existing = self._load(domain)
            if sample_hash in existing.get("sample_hashes", []):
                existing["last_encoded"] = 0
                existing["last_skipped"] = 1
                self._save(existing)
                return self.domain_status(domain)
        vector = np.asarray(self.encoder([text]), dtype="float32")[0]
        with self.lock:
            adapter = self._load(domain)
            self._apply_batch(
                adapter,
                [text],
                [label],
                vector.reshape(1, -1),
                [sample_hash],
            )
            return self.domain_status(domain)

    def adapt_domain(
        self,
        domain: str,
        samples: list[tuple[str, str]],
    ) -> dict:
        if self.encoder is None:
            raise ValueError("BGE 向量服务不可用，请启动服务后重试训练")
        usable = [
            (text, label)
            for text, label in samples
            if text.strip() and label
        ]
        if not usable:
            raise ValueError("没有可用于神经适配器训练的数据")
        with self.lock:
            adapter = self._load(domain)
            if not adapter["labels"]:
                return self.fit_domain(domain, usable)
            if len(adapter.get("sample_hashes", [])) != len(adapter["labels"]):
                # Migrate pre-hash adapters once from authoritative samples.
                return self.fit_domain(domain, usable)
            existing_hashes = set(adapter.get("sample_hashes", []))
            unseen = [
                (text, label)
                for text, label in usable
                if _sample_key(text, label) not in existing_hashes
            ]
            if not unseen:
                adapter["last_encoded"] = 0
                adapter["last_skipped"] = len(usable)
                self._save(adapter)
                return self.domain_status(domain)
        vectors = np.asarray(
            self.encoder([text for text, _ in unseen]),
            dtype="float32",
        )
        with self.lock:
            adapter = self._load(domain)
            self._apply_batch(
                adapter,
                [text for text, _ in unseen],
                [label for _, label in unseen],
                vectors,
                [_sample_key(text, label) for text, label in unseen],
            )
            adapter["last_skipped"] = len(usable) - len(unseen)
            self._save(adapter)
            return self.domain_status(domain)

    def predict(self, domain: str, text: str) -> dict:
        vector = np.asarray(self.encoder([text]), dtype="float32")[0]
        with self.lock:
            adapter = self._load(domain)
            self._assert_compatible(adapter)
            return self._predict_vector(adapter, vector)

    def status(self) -> dict:
        if self.encoder is None:
            return {"name": "本库 BGE 分类器", "available": False, "running": False,
                    "model": None, "domains": [], "error": "BGE 向量服务不可用"}
        with self.lock:
            domains = []
            for path in sorted(self.adapter_dir.glob("*.joblib")):
                try:
                    adapter = joblib.load(path)
                    domains.append(
                        {
                            "domain": adapter.get("domain"),
                            "samples_seen": adapter.get("samples_seen", 0),
                            "classes": adapter.get("classes", []),
                            "encoder_id": adapter.get("encoder_id"),
                            "embedding_dim": adapter.get("embedding_dim", 0),
                            "updated_at": adapter.get("updated_at"),
                        }
                    )
                except Exception:
                    continue
            return {
                "name": "知识库神经适配器",
                "available": bool(domains),
                "running": True,
                "model": "frozen encoder + per-domain adapter",
                "device": "cpu",
                "domains": domains,
                "algorithm": (
                    "冻结语义编码 + 知识库独立分类头 + 原型记忆"
                ),
            }

    def reset(self) -> None:
        with self.lock:
            self._adapters.clear()
            for path in self.adapter_dir.glob("*.joblib"):
                path.unlink(missing_ok=True)
