"""Run a trusted SetFit release bundle as a loopback-only prediction service."""

import argparse
from hashlib import file_digest
import hmac
from importlib.metadata import version
import json
import os
from pathlib import Path
import re

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field
import uvicorn

# Keep this module independent: it is copied into exported inference bundles.
BASE_MODEL = "BAAI/bge-base-zh-v1.5"
EMBEDDING_DIMENSION = 768


class BundleError(ValueError):
    pass


ENCODER_FILES = {
    "config.json", "modules.json", "model.safetensors", "tokenizer.json",
    "tokenizer_config.json", "sentence_bert_config.json",
    "config_sentence_transformers.json", "1_Pooling/config.json",
}
OPTIONAL_ENCODER_FILES = {"special_tokens_map.json", "vocab.txt", "added_tokens.json"}
PACKAGE_FILES = {"head.joblib", "labels.json", "dependencies.txt", "README.md", "BGE-LICENSE.txt"}
PORTABLE_FILES = {"inference.py", "example_client.py", "requirements.txt", "start.bat"}
RUNTIME_PACKAGES = (
    "fastapi", "huggingface-hub", "joblib", "numpy", "pydantic", "safetensors",
    "scikit-learn", "scipy", "sentence-transformers", "tokenizers", "torch",
    "transformers", "uvicorn",
)
VERSION_PATTERN = r"[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?"


def runtime_versions() -> dict:
    return {package: version(package) for package in RUNTIME_PACKAGES}


def measure(path: Path) -> dict:
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    return {"sha256": digest, "bytes": path.stat().st_size}


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise BundleError(f"无法读取 {path.name}") from exc


def check_modules(path: Path) -> None:
    modules = read_json(path)
    expected = [
        ("", "Transformer", "base.modules.transformer"),
        ("1_Pooling", "Pooling", "sentence_transformer.modules.pooling"),
        ("2_Normalize", "Normalize", "sentence_transformer.modules.normalize"),
    ]
    if (
        not isinstance(modules, list)
        or len(modules) not in (2, 3)
        or any(not isinstance(module, dict) for module in modules)
        or any(
            module.get("path") != directory
            or module.get("type") not in {
                f"sentence_transformers.models.{name}",
                f"sentence_transformers.{location}.{name}",
            }
            for module, (directory, name, location) in zip(modules, expected)
        )
    ):
        raise BundleError("modules.json 包含不支持的模块或路径")


def validate_bundle(directory: Path) -> dict:
    root = directory.resolve()
    if not root.is_dir():
        raise BundleError("找不到模型交付目录")
    manifest = read_json(root / "manifest.json")
    if (
        not isinstance(manifest, dict)
        or manifest.get("format") != 1
        or manifest.get("base_model") != BASE_MODEL
        or manifest.get("embedding_dim") != EMBEDDING_DIMENSION
        or not isinstance(manifest.get("version"), str)
        or not re.fullmatch(VERSION_PATTERN, manifest["version"])
        or not isinstance(manifest.get("rule_version"), str)
        or not manifest["rule_version"].strip()
        or not isinstance(manifest.get("dependencies"), dict)
        or set(manifest["dependencies"]) != set(RUNTIME_PACKAGES)
        or not isinstance(manifest.get("files"), dict)
    ):
        raise BundleError("模型清单格式或 BGE 版本不兼容")
    required = PACKAGE_FILES | {f"encoder/{name}" for name in ENCODER_FILES}
    permitted = required | PORTABLE_FILES | {f"encoder/{name}" for name in OPTIONAL_ENCODER_FILES}
    files = set()
    for path in root.rglob("*"):
        rel = path.relative_to(root).as_posix()
        if path.is_symlink() or path.is_junction():
            raise BundleError(f"模型包包含链接：{rel}")
        if path.is_file():
            # Importing the included runtime normally writes this local cache.
            # Only cache names for the shipped Python modules are excluded.
            if re.fullmatch(r"__pycache__/(?:inference|example_client)\.cpython-[0-9]+(?:\.opt-[0-9]+)?\.pyc", rel):
                continue
            files.add(rel)
    extra = files - permitted - {"manifest.json"}
    if extra:
        raise BundleError(f"模型包包含未允许文件：{sorted(extra)[0]}")
    if not required.issubset(files) or (files - {"manifest.json"}) != set(manifest["files"]):
        raise BundleError("模型包文件与清单不一致")
    for path, expected in manifest["files"].items():
        if measure(root / path) != expected:
            raise BundleError(f"文件校验失败：{path}")
    labels = read_json(root / "labels.json")
    if (
        not isinstance(labels, list) or len(labels) < 2
        or any(not isinstance(label, str) or not label.strip() for label in labels)
        or len(set(labels)) != len(labels)
    ):
        raise BundleError("模型标签列表无效")
    check_modules(root / "encoder/modules.json")
    return manifest


class BundledModel:
    def __init__(self, manifest, encoder, head):
        self.manifest = manifest
        self.encoder = encoder
        self.head = head

    def predict(self, text: str) -> dict:
        import numpy as np

        vector = np.asarray(self.encoder.encode([text], show_progress_bar=False), dtype="float32")
        vector /= np.clip(np.linalg.norm(vector, axis=1, keepdims=True), 1e-9, None)
        scores = self.head.predict_proba(vector)[0]
        ranked = sorted(zip(self.head.classes_, scores), key=lambda pair: pair[1], reverse=True)
        label, score = ranked[0]
        confidence, margin = float(score), float(score - ranked[1][1])
        return {
            "label": str(label), "confidence": confidence, "margin": margin,
            "abstain": confidence < 0.55 or margin < 0.08,
        }


def load_bundle(directory: Path, device: str = "cpu") -> BundledModel:
    from importlib.metadata import PackageNotFoundError

    manifest = validate_bundle(directory)
    try:
        installed = runtime_versions()
    except PackageNotFoundError as exc:
        raise BundleError(f"缺少依赖：{exc.name}") from exc
    for name, required in manifest["dependencies"].items():
        if installed[name] != required:
            raise BundleError(f"依赖版本不一致：{name} (应为 {required})")
    import joblib
    from sentence_transformers import SentenceTransformer

    # Joblib is executable serialization. Only open bundles from trusted issuers.
    try:
        head = joblib.load(directory / "head.joblib")
        labels = read_json(directory / "labels.json")
        head_labels = list(head.classes_)
        head_width = head.n_features_in_
    except (OSError, EOFError, ValueError, TypeError, AttributeError) as exc:
        raise BundleError("分类头文件无法加载") from exc
    if head_labels != labels or head_width != EMBEDDING_DIMENSION:
        raise BundleError("分类头的标签或向量维数与清单不符")
    encoder = SentenceTransformer(
        str(directory / "encoder"), device=device, trust_remote_code=False, local_files_only=True,
    )
    if encoder.get_sentence_embedding_dimension() != EMBEDDING_DIMENSION:
        raise BundleError("编码器向量维数错误")
    return BundledModel(manifest, encoder, head)


class PredictionInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    text: str = Field(min_length=1, max_length=10000)


def create_app(model, *, token: str) -> FastAPI:
    if len(token) < 16:
        raise ValueError("TAGLOOP_INFERENCE_TOKEN 至少需要 16 个字符")
    expected = f"Bearer {token}".encode()
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/health")
    def health():
        return {"status": "ok", "model_version": model.manifest["version"]}

    @app.post("/predict")
    def predict(body: PredictionInput, authorization: str = Header(default="")):
        if not hmac.compare_digest(authorization.encode(), expected):
            raise HTTPException(status_code=401, detail="需要有效的推理令牌")
        return {
            **model.predict(body.text),
            "model_version": model.manifest["version"],
            "rule_version": model.manifest["rule_version"],
        }

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--port", type=int, default=4183)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    token = os.environ.get("TAGLOOP_INFERENCE_TOKEN", "")
    if len(token) < 16:
        parser.error("请先设置至少 16 个字符的 TAGLOOP_INFERENCE_TOKEN")
    try:
        model = load_bundle(args.bundle, args.device)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    uvicorn.run(create_app(model, token=token), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
