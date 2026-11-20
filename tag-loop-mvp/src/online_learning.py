"""Incremental text learner used after every human review.

This is the true online-learning path in the MVP. JEV weights remain frozen;
human corrections update this lightweight classifier immediately.
"""

from __future__ import annotations

import threading
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier


class OnlineTextLearner:
    def __init__(self, model_path: Path):
        self.model_path = Path(model_path)
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.classifier: SGDClassifier | None = None
        self.classes: list[str] = []
        self.class_counts: Counter[str] = Counter()
        self.updates = 0
        self.samples_seen = 0
        self.updated_at: str | None = None
        self._load()

    @staticmethod
    def _vectorizer() -> HashingVectorizer:
        return HashingVectorizer(
            analyzer="char",
            ngram_range=(1, 3),
            n_features=2**18,
            alternate_sign=False,
            norm="l2",
        )

    def _load(self) -> None:
        if not self.model_path.exists():
            return
        try:
            artifact = joblib.load(self.model_path)
            self.classifier = artifact["classifier"]
            self.classes = list(artifact.get("classes", []))
            self.class_counts = Counter(artifact.get("class_counts", {}))
            self.updates = int(artifact.get("updates", 0))
            self.samples_seen = int(artifact.get("samples_seen", 0))
            self.updated_at = artifact.get("updated_at")
        except Exception:
            self.classifier = None
            self.classes = []
            self.class_counts = Counter()
            self.updates = 0
            self.samples_seen = 0
            self.updated_at = None

    def _save(self) -> None:
        joblib.dump(
            {
                "classifier": self.classifier,
                "classes": self.classes,
                "class_counts": dict(self.class_counts),
                "updates": self.updates,
                "samples_seen": self.samples_seen,
                "updated_at": self.updated_at,
            },
            self.model_path,
        )

    def ready(self) -> bool:
        return self.classifier is not None and bool(self.classes)

    def reset(self) -> None:
        with self.lock:
            self.classifier = None
            self.classes = []
            self.class_counts = Counter()
            self.updates = 0
            self.samples_seen = 0
            self.updated_at = None
            self.model_path.unlink(missing_ok=True)

    def fit_batch(self, samples: list[tuple[str, str]], labels: list[str]) -> dict:
        """Reset from an explicit trusted batch, used by initial seed/retrain."""
        usable = [(text, label) for text, label in samples if text.strip() and label]
        if len(usable) < 2:
            return self.status()
        with self.lock:
            texts = [text for text, _ in usable]
            targets = np.asarray([label for _, label in usable])
            all_classes = np.asarray(sorted(set(labels) | set(targets.tolist())))
            counts = Counter(targets.tolist())
            sample_weight = np.asarray(
                [
                    max(1.0, len(usable) / (len(all_classes) * counts[label]))
                    for label in targets
                ],
                dtype=float,
            )
            classifier = SGDClassifier(
                loss="log_loss",
                penalty="l2",
                alpha=2e-6,
                learning_rate="optimal",
                random_state=42,
            )
            classifier.partial_fit(
                self._vectorizer().transform(texts),
                targets,
                classes=all_classes,
                sample_weight=sample_weight,
            )
            self.classifier = classifier
            self.classes = all_classes.tolist()
            self.class_counts = counts
            self.updates += 1
            self.samples_seen = len(usable)
            self.updated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            self._save()
            return self.status()

    def learn(self, text: str, label: str, labels: list[str]) -> dict:
        """Immediately update parameters after one human review."""
        if not text.strip() or not label:
            return self.status()
        with self.lock:
            all_classes = np.asarray(sorted(set(labels) | {label}))
            if self.classifier is None:
                self.classifier = SGDClassifier(
                    loss="log_loss",
                    penalty="l2",
                    alpha=2e-6,
                    learning_rate="optimal",
                    random_state=42,
                )
                self.classes = all_classes.tolist()
            elif label not in self.classes:
                # SGD cannot add a class after the initial partial_fit. A full
                # reset is required if labels were reconfigured.
                self.reset()
                self.classifier = SGDClassifier(
                    loss="log_loss",
                    penalty="l2",
                    alpha=2e-6,
                    learning_rate="optimal",
                    random_state=42,
                )
                self.classes = all_classes.tolist()
            elif set(all_classes) != set(self.classes):
                all_classes = np.asarray(self.classes)

            self.class_counts[label] += 1
            total = sum(self.class_counts.values()) + 1
            weight = max(
                1.0,
                total / (len(self.classes) * self.class_counts[label]),
            )
            self.classifier.partial_fit(
                self._vectorizer().transform([text]),
                np.asarray([label]),
                classes=all_classes,
                sample_weight=np.asarray([weight], dtype=float),
            )
            self.updates += 1
            self.samples_seen += 1
            self.updated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            self._save()
            return self.status()

    def predict(self, text: str) -> dict:
        if not self.ready():
            raise ValueError("在线学习器还没有训练数据")
        with self.lock:
            probabilities = self.classifier.predict_proba(
                self._vectorizer().transform([text])
            )[0]
            best_index = int(np.argmax(probabilities))
            return {
                "label": str(self.classifier.classes_[best_index]),
                "confidence": float(probabilities[best_index]),
                "probabilities": {
                    str(label): float(probabilities[index])
                    for index, label in enumerate(self.classifier.classes_)
                },
            }

    def status(self) -> dict:
        return {
            "name": "在线学习器",
            "available": self.ready(),
            "running": self.ready(),
            "model": f"online-v{max(1, self.updates)}" if self.ready() else None,
            "device": "cpu",
            "updates": self.updates,
            "samples_seen": self.samples_seen,
            "updated_at": self.updated_at,
            "algorithm": "HashingVectorizer + incremental SGD logistic regression",
        }
