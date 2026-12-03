"""Export existing reason adapters as self-contained, offline inference bundles.

No ML dependency, model loading, sample collection, or training is performed here.
``ready`` describes artifact validity; ``portable`` additionally requires the
content-based adapter format so ZIP transport cannot break a timestamp signature.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import file_digest, sha256
import json
from math import isfinite
import os
from pathlib import Path
import shutil
import stat
from tempfile import mkdtemp
from time import sleep
from zipfile import BadZipFile, ZipFile

from .reason_learning import ReasonLearner, ReasonLearningError


class ReasonExportError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


_BASE_NAMES = {
    "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "added_tokens.json", "generation_config.json", "model.safetensors.index.json",
    "vocab.json", "merges.txt", "chat_template.jinja", "tokenizer.model",
    "sentencepiece.bpe.model", "LICENSE", "LICENSE.txt", "LICENSE.md", "NOTICE", "README.md",
}
_METADATA_NAMES = {
    "format", "knowledge_base", "base_signature", "sample_count", "optimizer_steps",
    "trained_at", "training_loss",
}
_REQUIREMENTS = "torch>=2.2,<3\ntransformers>=4.57,<6\nsafetensors>=0.4.3,<1\n"


@lru_cache(maxsize=16)
def _cached_learner(models: Path, base: Path) -> ReasonLearner:
    # ReasonLearner invalidates its content-signature cache using complete file stats.
    return ReasonLearner(models, base)


def _absolute(path: Path) -> Path:
    result = Path(os.path.abspath(os.fspath(path)))
    if str(result).startswith(("\\\\", "//")):
        raise ReasonExportError("unsafe_path", "模型导出只接受可信的本地路径。")
    return result


def _checked_stat(path: Path, *, directory: bool = False):
    for parent in reversed((path, *path.parents)):
        details = parent.lstat()
        if stat.S_ISLNK(details.st_mode) or getattr(details, "st_file_attributes", 0) & 0x400:
            raise ReasonExportError("unsafe_path", "模型路径不能包含符号链接、目录联接或重解析点。")
    details = path.lstat()
    if directory:
        valid = stat.S_ISDIR(details.st_mode)
    else:
        valid = stat.S_ISREG(details.st_mode) and details.st_nlink == 1
    if not valid:
        raise ReasonExportError("unsafe_path", "模型来源必须是普通本地文件或目录，不能使用硬链接。")
    return details


def _stamp(details) -> tuple:
    return (
        details.st_dev, details.st_ino, details.st_mode, details.st_size,
        details.st_mtime_ns, details.st_ctime_ns, details.st_nlink,
    )


@contextmanager
def _open_checked(path: Path):
    before = _checked_stat(path)
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(descriptor, "rb") as handle:
        opened = os.fstat(handle.fileno())
        # Windows lstat and fstat expose different ctime semantics; compare identity
        # across APIs, then compare each API's complete stamp against itself.
        if _stamp(opened)[:5] + (opened.st_nlink,) != _stamp(before)[:5] + (before.st_nlink,):
            raise ReasonExportError("source_changed", "模型来源在读取期间发生变化，请稍后重试导出。")
        yield handle
        if _stamp(os.fstat(handle.fileno())) != _stamp(opened) or _stamp(_checked_stat(path)) != _stamp(before):
            raise ReasonExportError("source_changed", "模型来源在读取期间发生变化，请稍后重试导出。")


def _snapshot(path: Path) -> dict:
    details = _checked_stat(path)
    with _open_checked(path) as handle:
        digest = file_digest(handle, "sha256").hexdigest()
    return {"sha256": digest, "size": details.st_size, "stamp": _stamp(details)}


def _base_paths(base: Path) -> list[Path]:
    _checked_stat(base, directory=True)
    files = sorted(
        path for path in base.iterdir()
        if path.name in _BASE_NAMES or path.name.endswith(".safetensors")
    )
    for path in files:
        _checked_stat(path)
    names = {path.name for path in files}
    if not {"config.json", "tokenizer.json"}.issubset(names) or not any(
        name.endswith(".safetensors") for name in names
    ):
        raise ReasonExportError("base_model_missing", "理由生成基座模型缺失或不完整。")
    index = base / "model.safetensors.index.json"
    if index.name in names:
        with _open_checked(index) as handle:
            metadata = json.load(handle)
        mapping = metadata.get("weight_map") if isinstance(metadata, dict) else None
        if not isinstance(mapping, dict) or not mapping or any(
            not isinstance(name, str) or name not in names or not name.endswith(".safetensors")
            for name in mapping.values()
        ):
            raise ReasonExportError("base_model_invalid", "理由基座的分片索引不完整或包含非法路径。")
    return files


def _adapter_metadata(path: Path, domain: str) -> dict:
    try:
        with _open_checked(path) as handle, ZipFile(handle) as archive:
            entries = archive.infolist()
            if len(entries) != 2 or {entry.filename for entry in entries} != {"metadata.json", "adapter.safetensors"}:
                raise ValueError("Unexpected adapter files")
            if any(entry.flag_bits & 1 or stat.S_ISLNK(entry.external_attr >> 16) for entry in entries):
                raise ValueError("Unsafe adapter entries")
            if archive.getinfo("metadata.json").file_size > 1024 * 1024:
                raise ValueError("Oversized metadata")
            metadata = json.loads(archive.read("metadata.json"))
            if (
                not isinstance(metadata, dict) or set(metadata) - _METADATA_NAMES
                or type(metadata.get("format")) is not int or metadata["format"] not in (1, 2)
                or metadata.get("knowledge_base") != domain
                or not isinstance(metadata.get("base_signature"), str)
                or len(metadata["base_signature"]) != 64
                or archive.getinfo("adapter.safetensors").file_size <= 0
            ):
                raise ValueError("Invalid adapter metadata")
            for key in ("sample_count", "optimizer_steps"):
                if key in metadata and (type(metadata[key]) is not int or metadata[key] < 0):
                    raise ValueError("Invalid training metric")
            if "training_loss" in metadata and (
                type(metadata["training_loss"]) not in (int, float)
                or not isfinite(metadata["training_loss"]) or metadata["training_loss"] < 0
            ):
                raise ValueError("Invalid training loss")
            if "trained_at" in metadata:
                if not isinstance(metadata["trained_at"], str) or len(metadata["trained_at"]) > 64:
                    raise ValueError("Invalid training timestamp")
                datetime.fromisoformat(metadata["trained_at"])
            # Validate ZIP CRC without parsing tensors or importing any ML library.
            with archive.open("adapter.safetensors") as weights:
                while weights.read(1024 * 1024):
                    pass
            return metadata
    except FileNotFoundError as exc:
        raise ReasonExportError("not_trained", "当前知识库尚未训练理由模型。") from exc
    except (BadZipFile, KeyError, ValueError, TypeError, UnicodeError, RuntimeError) as exc:
        if isinstance(exc, ReasonExportError):
            raise
        raise ReasonExportError("adapter_invalid", "理由适配器无效，或包含推理之外的文件和元数据。") from exc


def _inspect(model_root: Path, base_root: Path, domain: str) -> tuple:
    try:
        domain = ReasonLearner._domain(domain)
        models, base = _absolute(model_root), _absolute(base_root)
        if not models.exists():
            raise ReasonExportError("not_trained", "当前知识库尚未训练理由模型。")
        _checked_stat(models, directory=True)
        files = _base_paths(base)
        learner = _cached_learner(models, base)
        # Only this fixed SHA256-derived filename is ever used to choose an adapter.
        adapter = learner._checkpoint_path(domain)
        metadata = _adapter_metadata(adapter, domain)
        signature = learner._base_signature(metadata["format"])
        if not signature:
            raise ReasonExportError("base_model_missing", "理由生成基座模型缺失或不完整。")
        if signature != metadata["base_signature"]:
            raise ReasonExportError("base_model_changed", "理由适配器与当前基座模型签名不匹配。")
        return domain, base, files, adapter, metadata
    except ReasonLearningError as exc:
        raise ReasonExportError(exc.code, str(exc)) from exc
    except FileNotFoundError as exc:
        raise ReasonExportError("base_model_missing", "理由生成基座模型缺失或不完整。") from exc
    except (OSError, ValueError, TypeError) as exc:
        if isinstance(exc, ReasonExportError):
            raise
        raise ReasonExportError("export_unavailable", "无法读取理由模型文件。") from exc


def reason_export_status(model_root: Path, base_root: Path, domain: str) -> dict:
    """Inspect exportability using local bytes only, regardless of installed ML packages."""
    try:
        domain, base, _, _, metadata = _inspect(model_root, base_root, domain)
        portable = metadata["format"] == 2
        return {
            "ready": True, "portable": portable, "knowledge_base": domain,
            "base_model": base.name, "adapter_format": metadata["format"],
            "reason": None if portable else "legacy_adapter_not_portable",
            "message": "可导出完整独立理由推理包。" if portable else "旧版适配器依赖文件时间戳，不能保证跨机器迁移。",
        }
    except ReasonExportError as exc:
        return {"ready": False, "portable": False, "reason": exc.code, "message": str(exc)}


def _copy_verified(source: Path, destination: Path, expected: dict) -> None:
    if _stamp(_checked_stat(source)) != expected["stamp"]:
        raise ReasonExportError("source_changed", "模型来源在导出期间发生变化，请稍后重试。")
    destination.parent.mkdir(parents=True, exist_ok=True)
    digest = sha256()
    size = 0
    with _open_checked(source) as source_handle, destination.open("xb") as target:
        while chunk := source_handle.read(1024 * 1024):
            target.write(chunk)
            digest.update(chunk)
            size += len(chunk)
    if digest.hexdigest() != expected["sha256"] or size != expected["size"]:
        raise ReasonExportError("source_changed", "模型来源在导出期间发生变化，请稍后重试。")


def build_reason_bundle(
    model_root: Path, base_root: Path, domain: str, output: Path, *, version: str, rule_version: str,
) -> dict:
    """Atomically create a new bundle directory; preserve every existing source and output."""
    output = _absolute(output)
    if os.path.lexists(output):
        raise ReasonExportError("output_exists", "导出目录已经存在，请使用新目录。")
    if any(not isinstance(value, str) or not value.strip() or len(value) > 256 for value in (version, rule_version)):
        raise ReasonExportError("invalid_input", "请提供有效的模型版本和制度版本。")
    domain, base, files, adapter, metadata = _inspect(model_root, base_root, domain)
    if metadata["format"] != 2:
        raise ReasonExportError("legacy_adapter_not_portable", "旧版适配器依赖文件时间戳，不能保证跨机器迁移。")
    for source_root in (base, _absolute(model_root)):
        if output.is_relative_to(source_root) or source_root.is_relative_to(output):
            raise ReasonExportError("unsafe_path", "导出目录不能与模型来源目录相互包含。")
    output.parent.mkdir(parents=True, exist_ok=True)
    _checked_stat(output.parent, directory=True)
    source_module = _absolute(Path(__file__).with_name("reason_learning.py"))
    sources = [(path, f"base/{path.name}") for path in files]
    sources.extend(((adapter, "adapter.zip"), (source_module, "reason_learning.py")))
    snapshots = {source: _snapshot(source) for source, _ in sources}
    stage = Path(mkdtemp(prefix=f".{output.name}.tmp-", dir=output.parent))
    try:
        for source, relative in sources:
            _copy_verified(source, stage / relative, snapshots[source])
        # Detect atomic checkpoint replacement, file edits, and changes to the base file set.
        if _base_paths(base) != files or any(_snapshot(source) != snapshots[source] for source, _ in sources):
            raise ReasonExportError("source_changed", "模型来源在导出期间发生变化，请稍后重试。")
        copied = ReasonLearner(stage, stage / "base")
        if (
            _adapter_metadata(stage / "adapter.zip", domain) != metadata
            or copied._base_signature(metadata["format"]) != metadata["base_signature"]
        ):
            raise ReasonExportError("source_changed", "导出后的理由基座签名校验失败。")
        generated = {
            "predict_reason.py": _PREDICT_REASON,
            "requirements.txt": _REQUIREMENTS,
            "README.md": _readme(domain, version.strip(), rule_version.strip()),
            "__init__.py": "from .predict_reason import ReasonModel, generate_reason, verify_bundle\n",
        }
        for relative, contents in generated.items():
            (stage / relative).write_text(contents, encoding="utf-8", newline="\n")
        records = {}
        for path in sorted(stage.rglob("*")):
            if path.is_file():
                snapshot = _snapshot(path)
                records[path.relative_to(stage).as_posix()] = {key: snapshot[key] for key in ("sha256", "size")}
        manifest = {
            "schema_version": 1, "bundle_type": "reason-inference", "portable": True,
            "version": version.strip(), "rule_version": rule_version.strip(),
            "knowledge_base": domain, "base_model": base.name,
            "adapter_format": metadata["format"], "base_signature": metadata["base_signature"],
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "python": ">=3.11", "dependencies": _REQUIREMENTS.strip().splitlines(), "files": records,
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for attempt in range(5):
            if os.path.lexists(output):
                raise ReasonExportError("output_exists", "导出目录已经存在，请使用新目录。")
            try:
                stage.rename(output)
                break
            except PermissionError as exc:
                if os.name != "nt" or getattr(exc, "winerror", None) not in (5, 32, 33) or attempt == 4:
                    raise
                # A Windows scanner can briefly hold a just-written Python file.
                sleep(0.025 * 2 ** attempt)
        return manifest
    except ReasonExportError:
        raise
    except (OSError, ValueError, TypeError) as exc:
        raise ReasonExportError("export_failed", "理由模型导出失败，未生成可用的推理包。") from exc
    finally:
        # The only recursive deletion target is this verified sibling temporary directory.
        if stage.exists() and stage.parent == output.parent and stage.name.startswith(f".{output.name}.tmp-"):
            _checked_stat(stage, directory=True)
            shutil.rmtree(stage)


def _readme(domain: str, version: str, rule_version: str) -> str:
    return f'''# 独立理由模型推理包

模型版本：{version}。制度版本：{rule_version}。
包含完整 Qwen 基座、原始 adapter.zip、原始 reason_learning.py 和独立推理入口。
未包含人工审核记录、训练样本、业务数据库或原项目服务。
保留原知识库标识 {json.dumps(domain, ensure_ascii=False)}，仅用于 adapter 兼容性校验，不能改名。

使用 Python 3.11 或更高版本。先在目标机器的 Python 环境安装依赖：

    python -m pip install -r requirements.txt
    python predict_reason.py --verify-only
    python predict_reason.py --evidence evidence.json --device cpu

evidence.json 是由调用方提供的 UTF-8 JSON 对象，必填 text（资产文本）和 label（已选级别）；
可选 category、purpose、sharing、owner、policy_references（制度标题、版本和摘录）。
也可用 --evidence - 从标准输入读取 JSON。标准输出为包含 reason 的 JSON；错误写到标准错误。
推理仅使用本地文件，不下载模型。默认有可用 CUDA 时使用 CUDA，否则使用 CPU。

其他 Python 项目可把本目录加入 sys.path 后调用：

    from predict_reason import ReasonModel
    model = ReasonModel(r"/absolute/path/to/bundle", device="cpu")
    reason = model.generate(evidence)

也支持把目录作为 Python 包导入，或使用 generate_reason(evidence, bundle_root=...)。
manifest.json 记录版本、制度版本、原始基座内容签名及每个文件的 SHA256/大小。
入口初始化会校验所有清单文件；--verify-only 不导入机器学习依赖、不加载模型。
请保留 base/LICENSE；基座的使用条款见该文件。重新训练不属于此推理入口。
'''


_PREDICT_REASON = r'''"""Standalone, offline inference for the accompanying reason adapter."""
import argparse
from hashlib import file_digest
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import stat
import sys


class BundleError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _safe_file(root, relative):
    if not isinstance(relative, str) or "\\" in relative or ":" in relative:
        raise BundleError("integrity_failed", "Invalid bundle file path")
    parts = PurePosixPath(relative)
    if parts.is_absolute() or ".." in parts.parts or not parts.parts:
        raise BundleError("integrity_failed", "Invalid bundle file path")
    path = root.joinpath(*parts.parts)
    for parent in reversed((path, *path.parents)):
        details = parent.lstat()
        if stat.S_ISLNK(details.st_mode) or getattr(details, "st_file_attributes", 0) & 0x400:
            raise BundleError("integrity_failed", "Bundle paths must not contain links")
    details = path.lstat()
    if not stat.S_ISREG(details.st_mode) or details.st_nlink != 1:
        raise BundleError("integrity_failed", "Bundle files must be ordinary local files")
    return path


def verify_bundle(bundle_root=None):
    root = Path(os.path.abspath(bundle_root or Path(__file__).parent))
    try:
        manifest = json.loads(_safe_file(root, "manifest.json").read_text(encoding="utf-8"))
        if (
            manifest.get("schema_version") != 1 or manifest.get("bundle_type") != "reason-inference"
            or manifest.get("adapter_format") != 2 or not isinstance(manifest.get("knowledge_base"), str)
            or not manifest["knowledge_base"].strip() or not isinstance(manifest.get("files"), dict)
        ):
            raise ValueError("Invalid manifest")
        files = manifest["files"]
        if not {"adapter.zip", "reason_learning.py", "predict_reason.py", "base/config.json", "base/tokenizer.json"}.issubset(files):
            raise ValueError("Incomplete manifest")
        if not any(name.startswith("base/") and name.endswith(".safetensors") for name in files):
            raise ValueError("Missing model weights")
        for relative, expected in files.items():
            path = _safe_file(root, relative)
            if path.stat().st_size != expected["size"]:
                raise ValueError("File size mismatch: " + relative)
            with path.open("rb") as handle:
                digest = file_digest(handle, "sha256").hexdigest()
            if digest != expected["sha256"]:
                raise ValueError("SHA256 mismatch: " + relative)
        return manifest
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        if isinstance(exc, BundleError):
            raise
        raise BundleError("integrity_failed", "Bundle integrity check failed: " + str(exc)) from exc


class ReasonModel:
    def __init__(self, bundle_root=None, *, device=None):
        self.root = Path(os.path.abspath(bundle_root or Path(__file__).parent))
        self.manifest = verify_bundle(self.root)
        # Load the included implementation, independent of the caller's module names.
        spec = importlib.util.spec_from_file_location("_portable_reason_learning", self.root / "reason_learning.py")
        implementation = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(implementation)
        bundle = self.root
        domain = self.manifest["knowledge_base"]

        class BundledLearner(implementation.ReasonLearner):
            def _checkpoint_path(self, requested_domain):
                if requested_domain != domain:
                    raise BundleError("invalid_input", "This bundle contains only its original knowledge base")
                return bundle / "adapter.zip"

        self._learner = BundledLearner(bundle, bundle / "base", device=device)
        metadata, _ = self._learner._read_checkpoint(domain)
        if metadata.get("base_signature") != self.manifest.get("base_signature"):
            raise BundleError("integrity_failed", "Adapter and manifest base signatures differ")

    def generate(self, evidence):
        return self._learner.generate(self.manifest["knowledge_base"], evidence)


def generate_reason(evidence, bundle_root=None, *, device=None):
    return ReasonModel(bundle_root, device=device).generate(evidence)


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Generate a review reason using the local model bundle")
    parser.add_argument("--evidence", help="UTF-8 evidence JSON file, or - for stdin")
    parser.add_argument("--device", help="cpu, cuda, or another torch device")
    parser.add_argument("--verify-only", action="store_true", help="Check SHA256 without loading a model")
    options = parser.parse_args(argv)
    try:
        if options.verify_only:
            manifest = verify_bundle()
            result = {"verified": True, "version": manifest["version"], "rule_version": manifest["rule_version"]}
        else:
            if not options.evidence:
                raise BundleError("invalid_input", "--evidence is required")
            if options.evidence == "-":
                evidence = json.load(sys.stdin)
            else:
                evidence = json.loads(Path(options.evidence).read_text(encoding="utf-8-sig"))
            if not isinstance(evidence, dict):
                raise BundleError("invalid_input", "Evidence must be a JSON object")
            result = {"reason": generate_reason(evidence, device=options.device)}
        print(json.dumps(result, ensure_ascii=False))
        return 0
    except (ValueError, OSError, ImportError, RuntimeError) as exc:
        print(json.dumps({"code": getattr(exc, "code", "inference_failed"), "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
'''
