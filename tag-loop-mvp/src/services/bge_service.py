"""BGE embeddings and per-knowledge-base SetFit-style few-shot learning."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import re
import threading
from datetime import datetime, timezone
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel, Field
import uvicorn
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_STORED
from starlette.background import BackgroundTask

from ..reason_learning import ReasonLearner, ReasonLearningError
from ..bge_adapter import ENTERPRISE_HEAD_PROFILES
from .tool_planner import LocalToolPlanner, PlanRequest


ROOT = Path(__file__).resolve().parents[2]
BASE_MODEL = "BAAI/bge-base-zh-v1.5"
EMBEDDING_DIMENSION = 768
MODEL_ROOT = ROOT / "models" / "setfit"
BGE_CACHE = ROOT / "models" / "bge"
EXPERIMENT_BUNDLE = ROOT / "models" / "experiments" / "public-enterprise-heads-20261210" / "bundle"
EXPERIMENT_TASKS = ("business_category", "sensitivity")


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


class EnterpriseTrialRequest(BaseModel):
    profile: Literal["general", "crm", "hr", "fin"]
    text: str = Field(min_length=1, max_length=4000)


def recruitment_contact_features(text: str) -> tuple[int, int, int, int]:
    """Evidence about recruiting contacts, used solely by the experimental HR head."""
    if not re.search(r"招聘|应聘|求职|面试|招募|候选|复试|校招|秋招|录用", text):
        return (0, 0, 0, 0)
    contact = re.search(r"电话|手机|联络(?:号码|方式)|联系(?:方式|号码)|邮箱|邮件地址|电邮|呼叫号码", text)
    person = re.search(r"候选人?|应聘者?|求职者?|报名人|报名者|被评|申请者?|申请人|面试者|作答者|投递人|笔试参加人", text)
    corporate = re.search(r"总机|服务(?:热)?线|对公|单位(?:统一|咨询|联系)|(?:公司|企业|组织方).{0,10}(?:热线|分机|号码|电话|邮箱)", text)
    visible_to_public = bool(re.search(r"已.{0,5}(?:公开|公示|发布)|对外发布|办公官网|面向公众|面向社会|公众可|对外公示|官方网站|公开招聘热线", text))
    visible_to_public &= not bool(re.search(r"未公开|未.{0,3}(?:公示|对外发布)|待公开", text))
    empty_or_removed = re.search(
        r"空白|未填写|未填充|没有装入|仅为字段|只是字段|实填信息为空|从未填写|所有行均为空|"
        r"虚构|样例号码|假的|无法回查|无法还原|无法关联|不可逆去标识|"
        r"(?:不含|无|没有|未附|不提供|不附|不记|不带)[^，。；]{0,16}(?:姓名|电话号码|号码|联系方式|手机号|个人(?:信息|数据|行|资料)|原始材料)|"
        r"(?:号码|电话|联系方式|邮箱)[^，。；]{0,10}(?:已|均已|已经)(?:删除|移除|去除)", text,
    )
    identified_despite_removal = re.search(r"(?:但|却|仍)[^，。；]{0,25}(?:保留|包含|附|能|可).{0,18}(?:号码|电话|手机|邮箱|本人)", text)
    missing_facts = re.search(r"是否|尚未核实|无法确认|无法判断|不清楚|还没确认|不能判断|看不出", text)
    actual_record = re.search(r"评语|评分|面评|反馈|测评|点评|笔试|作业|核对|联系方式|通知|保留|真实|私人|名册|逐人|逐条|可见|每位|各自", text)
    personal = bool(contact and person and actual_record and not missing_facts and
                    (identified_despite_removal or (not corporate and not empty_or_removed)))
    empty = bool(empty_or_removed and not identified_despite_removal)
    public_corporate = bool(corporate and visible_to_public)
    core = bool(re.search(
        r"生产.{0,14}(?:密钥|根凭证|主(?:访问)?凭证|管理员.{0,6}凭证)|"
        r"(?:快照|备份|全库归档|全量|恢复集).{0,30}(?:所有|全集团|全量|实名|证件|身份)|"
        r"(?:全集团|整个集团).{0,25}(?:恢复|备份|全量)|尚未.{0,8}(?:披露|公布).{0,22}(?:重组|收购|控制权)", text,
    ))
    return tuple(map(int, (personal, empty, public_corporate, core)))


def add_recruitment_features(vectors, texts):
    import numpy as np

    evidence = np.asarray([recruitment_contact_features(text) for text in texts], dtype=np.float32)
    return np.concatenate((vectors, 0.55 * evidence), axis=1)


class EnterpriseHeadExperiment:
    """Load the exact bundle encoder lazily, outside the regular BGE inference path."""

    def __init__(self, bundle: Path):
        self.bundle = bundle.resolve()
        self.lock = threading.Lock()
        self.loaded = None

    def manifest(self):
        manifest = json.loads((self.bundle / "manifest.json").read_text(encoding="utf-8"))
        if (not isinstance(manifest, dict) or manifest.get("base_model") != BASE_MODEL
                or manifest.get("embedding_dimension") != EMBEDDING_DIMENSION
                or manifest.get("profiles") != list(ENTERPRISE_HEAD_PROFILES) or not manifest.get("version")):
            raise ValueError("实验模型清单不兼容")
        required = {"encoder/model.safetensors", "encoder/config.json", "encoder/modules.json"}
        required.update(f"heads/{profile}/{task}.joblib"
                        for profile in ENTERPRISE_HEAD_PROFILES for task in EXPERIMENT_TASKS)
        files = manifest.get("files")
        if not isinstance(files, dict) or not required.issubset(files) or not all(
            (self.bundle / path).is_file() for path in required
        ):
            raise ValueError("实验模型缺少文件")
        return manifest

    def status(self):
        try:
            manifest = self.manifest()
        except (OSError, ValueError, TypeError, AttributeError):
            return {"available": False, "message": "找不到完整的企业分类实验包，请检查实验模型目录。"}
        return {
            "available": True,
            "version": manifest["version"],
            "profiles": [{"id": key, "label": name} for key, name in ENTERPRISE_HEAD_PROFILES.items()],
        }

    def load(self):
        import joblib
        from sentence_transformers import SentenceTransformer

        manifest = self.manifest()
        for relative, expected in manifest["files"].items():
            path = (self.bundle / relative).resolve()
            if not path.is_relative_to(self.bundle):
                raise ValueError("实验模型文件位置不正确")
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError("实验模型文件校验失败")
        encoder = SentenceTransformer(str(self.bundle / "encoder"), device="cpu", local_files_only=True,
                                      trust_remote_code=False)
        if encoder.get_embedding_dimension() != EMBEDDING_DIMENSION:
            raise ValueError("实验编码器维度不匹配")
        heads = {}
        recruitment_evidence = manifest.get("hr_recruitment_features") == 1
        for profile in ENTERPRISE_HEAD_PROFILES:
            for task in EXPERIMENT_TASKS:
                head = joblib.load(self.bundle / "heads" / profile / f"{task}.joblib")
                features = EMBEDDING_DIMENSION + (4 if recruitment_evidence and (profile, task) == ("hr", "sensitivity") else 0)
                if head.n_features_in_ != features or len(head.classes_) < 2:
                    raise ValueError("实验分类头不兼容")
                heads[profile, task] = head
        return manifest["version"], encoder, heads, recruitment_evidence

    def predict(self, profile: str, text: str):
        with self.lock:
            if self.loaded is None:
                self.loaded = self.load()
            version, encoder, heads, recruitment_evidence = self.loaded
            vector = encoder.encode([text], normalize_embeddings=True, show_progress_bar=False)
        result = {"profile": profile, "model_version": version, "review_required": True}
        for task in EXPERIMENT_TASKS:
            head = heads[profile, task]
            features = add_recruitment_features(vector, [text]) if recruitment_evidence and (profile, task) == ("hr", "sensitivity") else vector
            ranked = sorted(zip(head.classes_, head.predict_proba(features)[0]), key=lambda item: item[1], reverse=True)
            label, score = ranked[0]
            score = float(score)
            margin = score - float(ranked[1][1])
            result[task] = {
                "label": str(label), "score": score, "margin": margin,
                "low_confidence": score < 0.55 or margin < 0.08,
            }
        return result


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

        new_samples = [
            {"text": item.text.strip(), "label": item.label.strip()}
            for item in request.samples
            if item.text.strip() and item.label.strip()
        ]
        with self.lock:
            domain = self._load_domain(request.domain)
            if domain is None:
                raise ValueError("该知识库还没有 SetFit 模型，请先执行 fit")
            if not new_samples:
                raise ValueError("没有新的训练样本")

            historical_labels: dict[str, set[str]] = {}
            for item in domain["samples"]:
                historical_labels.setdefault(item["text"].strip(), set()).add(item["label"].strip())
            # Older snapshots can contain conflicting labels. Their order is not review chronology.
            labels_by_text = {
                text: next(iter(labels)) for text, labels in historical_labels.items() if len(labels) == 1
            }
            incoming_labels = {item["text"]: item["label"] for item in new_samples}
            updated = sum(labels_by_text.get(text) != label for text, label in incoming_labels.items())
            if not updated and len(labels_by_text) == len(domain["samples"]):
                return {**domain["metadata"], "head_encoded": 0, "skipped": len(new_samples)}

            labels_by_text.update(incoming_labels)
            classes = sorted(set(labels_by_text.values()))
            if len(classes) < 2:
                raise ValueError("增量训练至少需要两个不同级别的有效样本")
            samples = self._balanced_replay([
                {"text": text, "label": label} for text, label in labels_by_text.items()
            ])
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
                "classes": classes,
                "samples_seen": len(samples),
                "head_updates": int(domain["metadata"].get("head_updates", 0)) + 1,
                "updated_at": _now(),
                "head_encoded": len(samples),
                "skipped": len(new_samples) - updated,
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
    revisions = (
        EXPERIMENT_BUNDLE.with_name("bundle-hr-recruitment-v4"),
        EXPERIMENT_BUNDLE.with_name("bundle-hr-fin-v2"),
        EXPERIMENT_BUNDLE.with_name("bundle-crm-v2"),
    )
    experiment = EnterpriseHeadExperiment(next(
        (bundle for bundle in revisions if (bundle / "manifest.json").is_file()),
        EXPERIMENT_BUNDLE,
    ))
    reasons = ReasonLearner(
        ROOT / "models" / "reason_models",
        ROOT / "models" / "reason_base" / "Qwen2.5-0.5B-Instruct",
    )
    app = FastAPI(title="Tag Loop BGE SetFit")
    planner = LocalToolPlanner(Path(os.getenv("TAGLOOP_PLANNER_DIR") or reasons.base_model_dir))

    @app.post("/experiments/investigation/plan")
    def plan_investigation(request: PlanRequest):
        try:
            return planner.choose(request)
        except (OSError, RuntimeError, ValueError, ImportError, TypeError) as exc:
            raise HTTPException(503, "本地规划模型暂时不可用") from exc

    @app.exception_handler(ReasonLearningError)
    async def reason_error(_request, error: ReasonLearningError):
        return JSONResponse(
            status_code=400,
            content={"code": error.code, "error": str(error)},
        )

    @app.get("/health")
    def health():
        return service.status()

    @app.get("/experiments/enterprise-heads")
    def enterprise_heads_status():
        return experiment.status()

    @app.post("/experiments/enterprise-heads/predict")
    def try_enterprise_heads(request: EnterpriseTrialRequest):
        text = request.text.strip()
        if not text:
            raise HTTPException(400, "请填写资产描述")
        try:
            return {"result": experiment.predict(request.profile, text)}
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            raise HTTPException(503, "无法加载或运行企业分类实验模型") from exc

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
