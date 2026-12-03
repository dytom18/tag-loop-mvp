"""BGE embeddings and per-knowledge-base SetFit-style few-shot learning."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import threading
from datetime import datetime, timezone
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel
import uvicorn
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_STORED
from starlette.background import BackgroundTask

from ..reason_learning import ReasonLearner, ReasonLearningError


ROOT = Path(__file__).resolve().parents[2]
BASE_MODEL = "BAAI/bge-base-zh-v1.5"
EMBEDDING_DIMENSION = 768
MODEL_ROOT = ROOT / "models" / "setfit"
BGE_CACHE = ROOT / "models" / "bge"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _domain_key(domain: str) -> str:
    return hashlib.sha256(domain.encode("utf-8")).hexdigest()[:16]


def metadata_is_compatible(
    metadata: dict,
    model_name: str = BASE_MODEL,
    dimension: int = EMBEDDING_DIMENSION,
) -> bool:
    """Reject adapters built with a different base model or vector dimension."""
    try:
        stored_dimension = int(metadata.get("embedding_dim") or 0)
    except (TypeError, ValueError):
        return False
    return (
        metadata.get("base_model") == model_name
        and stored_dimension == dimension
    )


class EmbedRequest(BaseModel):
    texts: list[str]


class Sample(BaseModel):
    text: str
    label: str


class FitRequest(BaseModel):
    domain: str
    samples: list[Sample]
    num_epochs: int = 1
    batch_size: int = 8
    max_length: int = 256


class AdaptRequest(BaseModel):
    domain: str
    samples: list[Sample]


class PredictRequest(BaseModel):
    domain: str
    text: str
    abstain_threshold: float = 0.55
    margin_threshold: float = 0.08


class DeleteRequest(BaseModel):
    domain: str


class ReasonTrainRequest(BaseModel):
    domain: str
    samples: list[dict]


class ReasonGenerateRequest(BaseModel):
    domain: str
    evidence: dict


class ReasonResetRequest(BaseModel):
    confirm: Literal[True]


class BGEAdapterService:
    def __init__(self, model_name: str = BASE_MODEL):
        import torch
        from sentence_transformers import SentenceTransformer

        self.torch = torch
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        BGE_CACHE.mkdir(parents=True, exist_ok=True)
        MODEL_ROOT.mkdir(parents=True, exist_ok=True)
        self.base_model = SentenceTransformer(
            model_name,
            device=self.device,
            cache_folder=str(BGE_CACHE),
        )
        self.dimension = int(
            self.base_model.get_sentence_embedding_dimension()
        )
        if self.dimension != EMBEDDING_DIMENSION:
            raise RuntimeError(
                f"BGE embedding dimension must be {EMBEDDING_DIMENSION}, "
                f"got {self.dimension} from {model_name}"
            )
        self.lock = threading.RLock()
        self.cache: dict[str, dict] = {}

    def _domain_dir(self, domain: str) -> Path:
        return MODEL_ROOT / _domain_key(domain)

    def _load_domain(self, domain: str) -> dict | None:
        if domain in self.cache:
            return self.cache[domain]
        root = self._domain_dir(domain)
        metadata_path = root / "metadata.json"
        samples_path = root / "samples.json"
        head_path = root / "head.joblib"
        if not metadata_path.exists() or not samples_path.exists():
            return None
        import joblib
        from setfit import SetFitModel

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not metadata_is_compatible(metadata, self.model_name, self.dimension):
            return None
        samples = json.loads(samples_path.read_text(encoding="utf-8"))
        model = SetFitModel.from_pretrained(
            str(root / "encoder"),
            local_files_only=True,
        )
        model.to(self.device)
        head = joblib.load(head_path)
        record = {
            "domain": domain,
            "root": root,
            "metadata": metadata,
            "samples": samples,
            "model": model,
            "head": head,
        }
        self.cache[domain] = record
        return record

    @staticmethod
    def _balanced_replay(samples: list[dict], limit_per_class: int = 300):
        by_label: dict[str, list[dict]] = {}
        for sample in samples:
            by_label.setdefault(sample["label"], []).append(sample)
        balanced = []
        for label in sorted(by_label):
            items = by_label[label]
            if len(items) <= limit_per_class:
                balanced.extend(items)
            else:
                rng = random.Random(42)
                balanced.extend(rng.sample(items, limit_per_class))
        return balanced

    def _fit_head(self, embeddings, labels: list[str]):
        import numpy as np
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.linear_model import LogisticRegression

        labels_array = np.asarray(labels)
        counts = Counter(labels)
        min_count = min(counts.values())
        base = LogisticRegression(
            max_iter=1500,
            class_weight="balanced",
            random_state=42,
        )
        if len(labels) >= 8 and min_count >= 2:
            folds = min(3, min_count)
            head = CalibratedClassifierCV(
                base,
                method="sigmoid",
                cv=folds,
            )
        else:
            head = base
        head.fit(np.asarray(embeddings), labels_array)
        return head

    def _encode(self, model, texts: list[str], batch_size: int = 16):
        import numpy as np

        vectors = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
        )
        vectors = np.asarray(vectors, dtype="float32")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.clip(norms, 1e-9, None)

    def fit(self, request: FitRequest) -> dict:
        from setfit import SetFitModel
        import joblib

        usable = self._balanced_replay(
            [
                {"text": item.text.strip(), "label": item.label.strip()}
                for item in request.samples
                if item.text.strip() and item.label.strip()
            ]
        )
        if len(usable) < 2:
            raise ValueError("至少需要两个有效样本")
        labels = [item["label"] for item in usable]
        classes = sorted(set(labels))
        if len(classes) < 2:
            raise ValueError("至少需要两个不同标签")
        class_to_id = {label: index for index, label in enumerate(classes)}
        root = self._domain_dir(request.domain)
        root.mkdir(parents=True, exist_ok=True)
        with self.lock:
            model = SetFitModel.from_pretrained(
                self.model_name,
                labels=classes,
                device=self.device,
                cache_dir=str(BGE_CACHE),
            )
            model.fit(
                [item["text"] for item in usable],
                [class_to_id[label] for label in labels],
                num_epochs=max(1, request.num_epochs),
                batch_size=max(2, request.batch_size),
                max_length=max(64, request.max_length),
                show_progress_bar=False,
            )
            embeddings = self._encode(
                model,
                [item["text"] for item in usable],
                batch_size=request.batch_size,
            )
            head = self._fit_head(embeddings, labels)
            model.save_pretrained(str(root / "encoder"))
            joblib.dump(head, root / "head.joblib")
            samples = [
                {"text": item["text"], "label": item["label"]}
                for item in usable
            ]
            (root / "samples.json").write_text(
                json.dumps(samples, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            metadata = {
                "domain": request.domain,
                "base_model": self.model_name,
                "embedding_dim": self.dimension,
                "classes": classes,
                "samples_seen": len(samples),
                "encoder_finetunes": 1,
                "head_updates": 1,
                "device": self.device,
                "updated_at": _now(),
            }
            (root / "metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            self.cache[request.domain] = {
                "domain": request.domain,
                "root": root,
                "metadata": metadata,
                "samples": samples,
                "model": model,
                "head": head,
            }
        return metadata

    def adapt(self, request: AdaptRequest) -> dict:
        import joblib

        domain = self._load_domain(request.domain)
        if domain is None:
            raise ValueError("该知识库还没有 SetFit 模型，请先执行 fit")
        new_samples = [
            {"text": item.text.strip(), "label": item.label.strip()}
            for item in request.samples
            if item.text.strip() and item.label.strip()
        ]
        if not new_samples:
            raise ValueError("没有新的训练样本")
        with self.lock:
            existing = {
                (item["text"], item["label"])
                for item in domain["samples"]
            }
            added = [
                item
                for item in new_samples
                if (item["text"], item["label"]) not in existing
            ]
            if not added:
                return {**domain["metadata"], "head_encoded": 0, "skipped": len(new_samples)}
            samples = self._balanced_replay(domain["samples"] + added)
            texts = [item["text"] for item in samples]
            labels = [item["label"] for item in samples]
            embeddings = self._encode(domain["model"], texts)
            head = self._fit_head(embeddings, labels)
            joblib.dump(head, domain["root"] / "head.joblib")
            (domain["root"] / "samples.json").write_text(
                json.dumps(samples, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            domain["samples"] = samples
            domain["head"] = head
            metadata = {
                **domain["metadata"],
                "classes": sorted(set(labels)),
                "samples_seen": len(samples),
                "head_updates": int(domain["metadata"].get("head_updates", 0)) + 1,
                "updated_at": _now(),
                "head_encoded": len(samples),
                "skipped": len(new_samples) - len(added),
            }
            domain["metadata"] = metadata
            (domain["root"] / "metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        return metadata

    def predict(self, request: PredictRequest) -> dict:
        domain = self._load_domain(request.domain)
        if domain is None:
            raise ValueError("该知识库没有可用的 SetFit 模型")
        vector = self._encode(domain["model"], [request.text])[0]
        probabilities = domain["head"].predict_proba([vector])[0]
        classes = list(domain["head"].classes_)
        ranked = sorted(
            zip(classes, probabilities),
            key=lambda item: item[1],
            reverse=True,
        )
        label, confidence = ranked[0]
        margin = float(confidence - ranked[1][1]) if len(ranked) > 1 else 1.0
        abstain = (
            float(confidence) < request.abstain_threshold
            or margin < request.margin_threshold
        )
        return {
            "label": str(label),
            "confidence": float(confidence),
            "margin": margin,
            "abstain": abstain,
            "recommended_action": (
                "转人工复核" if abstain else "可进入融合决策"
            ),
            "probabilities": {
                str(label): float(probability)
                for label, probability in ranked
            },
            "encoder_id": f"bge-base-zh-{self.dimension}",
            "device": self.device,
        }

    def status(self) -> dict:
        domains = []
        ignored_domains = []
        for metadata_path in MODEL_ROOT.glob("*/metadata.json"):
            try:
                metadata = json.loads(
                    metadata_path.read_text(encoding="utf-8")
                )
                if metadata_is_compatible(
                    metadata,
                    self.model_name,
                    self.dimension,
                ):
                    domains.append(metadata)
                else:
                    ignored_domains.append(
                        {
                            "domain": metadata.get("domain"),
                            "base_model": metadata.get("base_model"),
                            "embedding_dim": metadata.get("embedding_dim"),
                        }
                    )
            except Exception:
                continue
        return {
            "name": "BGE SetFit 适配器",
            "available": True,
            "running": True,
            "base_model": self.model_name,
            "embedding_dim": self.dimension,
            "device": self.device,
            "domains": domains,
            "ignored_domains": ignored_domains,
            "algorithm": "BGE-base + SetFit + calibrated LogisticRegression",
        }

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self.base_model.encode(
            texts,
            batch_size=16,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def delete(self, domain: str) -> None:
        import shutil

        root = self._domain_dir(domain)
        self.cache.pop(domain, None)
        if root.exists():
            shutil.rmtree(root)


def create_app() -> FastAPI:
    service = BGEAdapterService()
    reasons = ReasonLearner(
        ROOT / "models" / "reason_models",
        ROOT / "models" / "reason_base" / "Qwen2.5-0.5B-Instruct",
    )
    app = FastAPI(title="Tag Loop BGE SetFit")

    @app.exception_handler(ReasonLearningError)
    async def reason_error(_request, error: ReasonLearningError):
        return JSONResponse(
            status_code=400,
            content={"code": error.code, "error": str(error)},
        )

    @app.get("/health")
    def health():
        return service.status()

    @app.get('/models/export/status')
    def model_export_status(domain: str):
        from ..model_export import classification_export_status
        from ..reason_export import reason_export_status
        if not domain.strip() or len(domain) > 100:
            raise HTTPException(400, '请选择知识库')
        with service.lock:
            classification = classification_export_status(MODEL_ROOT, domain.strip())
        return {'classification': classification, 'reason': reason_export_status(
            ROOT / 'models/reason_models', ROOT / 'models/reason_base/Qwen2.5-0.5B-Instruct', domain.strip())}

    @app.get('/models/export')
    def model_export(domain: str, model_version: str, rule_version: str, kind: str = 'classification'):
        from ..model_export import classification_export_status, classification_model_path, validate_export_options
        from ..reason_export import reason_export_status, build_reason_bundle
        from tools.package_setfit import build_bundle
        domain, rule_version = domain.strip(), rule_version.strip()
        try:
            validate_export_options(domain, kind, model_version, rule_version)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        temporary = TemporaryDirectory(prefix='tagloop-model-export-')
        staging = Path(temporary.name)
        try:
            if kind == 'classification':
                with service.lock:
                    status = classification_export_status(MODEL_ROOT, domain)
                    if not status['ready']:
                        raise HTTPException(404, status['message'])
                    build_bundle(classification_model_path(MODEL_ROOT, domain), staging / 'bundle',
                                 version=model_version, rule_version=rule_version)
            else:
                model_root, base_root = ROOT / 'models/reason_models', ROOT / 'models/reason_base/Qwen2.5-0.5B-Instruct'
                status = reason_export_status(model_root, base_root, domain)
                if not status['portable']:
                    raise HTTPException(404, status['message'])
                build_reason_bundle(model_root, base_root, domain, staging / 'bundle',
                                    version=model_version, rule_version=rule_version)
            target = staging / f'tagloop-{kind}-{model_version}.zip'
            with ZipFile(target, 'w', compression=ZIP_STORED) as archive:
                for path in sorted((staging / 'bundle').rglob('*')):
                    if path.is_file() or path.is_dir():
                        archive.write(path, path.relative_to(staging / 'bundle').as_posix())
            return FileResponse(target, media_type='application/zip', filename=target.name,
                                headers={'Cache-Control': 'no-store'}, background=BackgroundTask(temporary.cleanup))
        except HTTPException:
            temporary.cleanup()
            raise
        except (OSError, ValueError) as exc:
            temporary.cleanup()
            raise HTTPException(400, str(exc)) from exc
        except Exception:
            temporary.cleanup()
            raise

    @app.post("/embed")
    def embed(request: EmbedRequest):
        return {"vectors": service.embed(request.texts)}

    @app.post("/fit")
    def fit(request: FitRequest):
        return {"result": service.fit(request)}

    @app.post("/adapt")
    def adapt(request: AdaptRequest):
        return {"result": service.adapt(request)}

    @app.post("/predict")
    def predict(request: PredictRequest):
        return {"result": service.predict(request)}

    @app.delete("/domain")
    @app.post("/delete-domain")
    def delete_domain(request: DeleteRequest):
        service.delete(request.domain)
        return {"deleted": True}

    @app.get("/reason/status")
    def reason_status(domain: str):
        return {"result": reasons.status(domain)}

    @app.post("/reason/train")
    def reason_train(request: ReasonTrainRequest):
        return {"result": reasons.train(request.domain, request.samples)}

    @app.post("/reason/generate")
    def reason_generate(request: ReasonGenerateRequest):
        return {"result": reasons.generate(request.domain, request.evidence)}

    @app.post("/reason/reset")
    def reason_reset(_request: ReasonResetRequest):
        reasons.reset()
        return {"result": True}

    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=4182)
    args = parser.parse_args()
    uvicorn.run(create_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
