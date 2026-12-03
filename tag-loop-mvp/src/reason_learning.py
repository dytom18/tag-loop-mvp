"""Local, knowledge-base-specific supervised fine-tuning for review reasons."""

from datetime import datetime, timezone
from hashlib import file_digest, sha256
from importlib.util import find_spec
import json
from math import isfinite
import os
from pathlib import Path
from random import Random
import re
from tempfile import NamedTemporaryFile
from threading import Lock
from zipfile import BadZipFile, ZipFile


DEFAULT_BASE_MODEL = (
    Path(__file__).resolve().parents[1]
    / "models" / "reason_base" / "Qwen2.5-0.5B-Instruct"
)
ADAPTER_FORMAT = 2
RANK = 4
PROMPT_TOKENS = 320
REASON_TOKENS = 96
SYSTEM_PROMPT = (
    "你是数据资产审核员。根据给定的资产事实、制度依据和分级结论，用中文写一段简短的审核理由。"
    "说明哪些事实支持已选级别。只使用提供的事实和制度，不要改判，也不要输出个人标识原值。"
)


class ReasonLearningError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _evidence_fields(evidence: dict) -> dict:
    if not isinstance(evidence, dict):
        raise ReasonLearningError("invalid_input", "理由生成证据必须为对象。")
    text = evidence.get("text")
    label = evidence.get("label")
    if not isinstance(text, str) or not text.strip() or not isinstance(label, str) or not label.strip():
        raise ReasonLearningError("invalid_input", "需要待分级资产文本与已选级别。")
    fields = {"级别": label.strip()[:80], "资产": text.strip()[:1800]}
    for key, display in (("category", "类别"), ("purpose", "用途"), ("sharing", "共享范围"), ("owner", "责任人")):
        value = evidence.get(key)
        if isinstance(value, str) and value.strip():
            fields[display] = value.strip()[:160]
    references = evidence.get("policy_references") or evidence.get("policies")
    if isinstance(references, list):
        excerpts = []
        for item in references[:3]:
            if isinstance(item, str) and item.strip():
                excerpts.append(item.strip()[:200])
            elif isinstance(item, dict):
                metadata = item.get("metadata")
                if isinstance(metadata, dict):
                    item = {**metadata, **item}
                details = " ".join(
                    item[key].strip()[:200]
                    for key in ("title", "version", "excerpt", "snippet", "text", "content")
                    if isinstance(item.get(key), str) and item[key].strip()
                )
                if details:
                    excerpts.append(details[:260])
        if excerpts:
            fields["制度参考"] = excerpts
    return fields


def _prompt_ids(tokenizer, fields: dict) -> list[int]:
    lines = []
    for name, value in fields.items():
        lines.append(f"{name}：{'；'.join(value) if isinstance(value, list) else value}")
    text = (
        "请用一句中文说明下面的资产事实如何支持已选级别，直接输出审核理由。"
        "缺少制度或事实时可以说明不足，不要补写材料未给出的制度或事实。\n"
        + "\n".join(lines)
    ).replace("<|", "＜|")
    rendered = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}],
        add_generation_prompt=True,
        tokenize=False,
    )
    ids = tokenizer.encode(rendered, add_special_tokens=False)
    if len(ids) > PROMPT_TOKENS:
        # Preserve the instructions and chosen label at the start, and the assistant turn at the end.
        ids = ids[:150] + ids[-(PROMPT_TOKENS - 150):]
    return ids


def _attach_lora(model, torch) -> dict:
    """Wrap only Qwen attention query/value projections and freeze all base weights."""
    class LowRankLinear(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            options = {"bias": False, "device": base.weight.device, "dtype": torch.float32}
            self.down = torch.nn.Linear(base.in_features, RANK, **options)
            self.up = torch.nn.Linear(RANK, base.out_features, **options)
            torch.nn.init.zeros_(self.up.weight)

        def forward(self, inputs):
            base_output = self.base(inputs)
            update = self.up(self.down(inputs.float()))
            return base_output + 2.0 * update.to(base_output.dtype)

    model.requires_grad_(False)
    targets = [
        (name, module) for name, module in model.named_modules()
        if name.rsplit(".", 1)[-1] in ("q_proj", "v_proj") and isinstance(module, torch.nn.Linear)
    ]
    if not targets:
        raise ReasonLearningError("base_model_incompatible", "理由基座模型缺少可训练的注意力投影。")
    adapters = {}
    for name, module in targets:
        parent, attribute = name.rsplit(".", 1)
        wrapped = LowRankLinear(module)
        setattr(model.get_submodule(parent), attribute, wrapped)
        adapters[f"{name}.down.weight"] = wrapped.down.weight
        adapters[f"{name}.up.weight"] = wrapped.up.weight
    return adapters


class ReasonLearner:
    def __init__(
        self,
        weights_dir: Path,
        base_model_dir: Path | None = None,
        min_samples: int = 3,
        *,
        device: str | None = None,
    ):
        self.weights_dir = Path(weights_dir)
        self.base_model_dir = Path(base_model_dir) if base_model_dir is not None else DEFAULT_BASE_MODEL
        self.min_samples = min_samples
        self.device = device
        self._work_lock = Lock()
        self._state_lock = Lock()
        self._signature_lock = Lock()
        self._signature_cache = None

    @staticmethod
    def _domain(domain: str) -> str:
        if not isinstance(domain, str) or not domain.strip():
            raise ReasonLearningError("invalid_input", "请选择理由模型所属的知识库。")
        return domain.strip()

    def _checkpoint_path(self, domain: str) -> Path:
        key = sha256(domain.encode("utf-8")).hexdigest()
        return self.weights_dir / f"reason-{key}.zip"

    def _base_files(self) -> list[Path]:
        base = self.base_model_dir
        files = [base / "config.json", base / "tokenizer.json", *sorted(base.glob("*.safetensors"))]
        try:
            if len(files) < 3 or not all(path.is_file() and path.stat().st_size for path in files):
                return []
        except OSError:
            return []
        return files

    def _base_signature(self, adapter_format: int = ADAPTER_FORMAT) -> str | None:
        files = self._base_files()
        if not files:
            return None
        try:
            if adapter_format == 1:
                stats = [path.stat() for path in files]
                if not all(stat.st_size for stat in stats):
                    return None
                stamps = [(path.name, stat.st_size, stat.st_mtime_ns) for path, stat in zip(files, stats)]
                return sha256(json.dumps(stamps).encode("utf-8")).hexdigest()

            optional = (
                "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
                "generation_config.json", "model.safetensors.index.json",
                "vocab.json", "merges.txt", "chat_template.jinja",
            )
            files.extend(path for name in optional if (path := self.base_model_dir / name).is_file())
            files.sort()
            with self._signature_lock:
                stats = [path.stat() for path in files]
                if not all(stat.st_size for stat in stats):
                    return None
                key = tuple(
                    (path.name, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)
                    for path, stat in zip(files, stats)
                )
                if self._signature_cache and self._signature_cache[0] == key:
                    return self._signature_cache[1]
                hashes = []
                for path in files:
                    with path.open("rb") as stream:
                        hashes.append((path.name, file_digest(stream, "sha256").hexdigest()))
                signature = sha256(json.dumps(hashes).encode("utf-8")).hexdigest()
                self._signature_cache = key, signature
                return signature
        except OSError:
            return None

    @staticmethod
    def _dependencies_available() -> bool:
        return all(find_spec(name) is not None for name in ("torch", "transformers", "safetensors"))

    def _read_checkpoint(self, domain: str, *, tensors: bool = False) -> tuple[dict, bytes | None]:
        try:
            with self._state_lock, ZipFile(self._checkpoint_path(domain)) as archive:
                metadata = json.loads(archive.read("metadata.json"))
                weights = archive.getinfo("adapter.safetensors")
                if (
                    not isinstance(metadata, dict)
                    or metadata.get("format") not in (1, ADAPTER_FORMAT)
                    or metadata.get("knowledge_base") != domain
                    or weights.file_size <= 0
                ):
                    raise ValueError("Invalid reason adapter metadata")
                return metadata, archive.read(weights) if tensors else None
        except FileNotFoundError as exc:
            raise ReasonLearningError("not_trained", "当前知识库尚未训练理由模型。") from exc
        except (OSError, BadZipFile, KeyError, ValueError, TypeError) as exc:
            raise ReasonLearningError("adapter_invalid", "当前知识库的理由适配器损坏，请重新训练。") from exc

    def status(self, domain: str) -> dict:
        domain = self._domain(domain)
        base_available = bool(self._base_files())
        dependencies = self._dependencies_available()
        error_code = None if base_available and dependencies else (
            "base_model_missing" if not base_available else "dependencies_missing"
        )
        metadata = {}
        try:
            metadata, _ = self._read_checkpoint(domain)
        except ReasonLearningError as exc:
            if exc.code != "not_trained":
                error_code = exc.code
        if metadata and base_available:
            signature = self._base_signature(metadata["format"])
            if not signature or metadata.get("base_signature") != signature:
                error_code = "base_model_changed"
        ready = bool(metadata) and not error_code
        return {
            "knowledge_base": domain,
            "status": "trained" if ready else ("unavailable" if error_code else "not_trained"),
            "available": bool(base_available and dependencies),
            "ready": ready,
            "base_model_available": base_available,
            "base_model": self.base_model_dir.name,
            "min_samples": self.min_samples,
            "sample_count": metadata.get("sample_count", 0),
            "optimizer_steps": metadata.get("optimizer_steps", 0),
            "trained_at": metadata.get("trained_at"),
            "training_loss": metadata.get("training_loss"),
            "error_code": error_code,
        }

    def _require_base(self, adapter_format: int = ADAPTER_FORMAT) -> str:
        signature = self._base_signature(adapter_format)
        if not signature:
            raise ReasonLearningError("base_model_missing", "理由生成基座模型缺失，请先部署本地模型。")
        if not self._dependencies_available():
            raise ReasonLearningError("dependencies_missing", "理由训练依赖缺失，请使用项目的机器学习环境。")
        return signature

    def _load_base(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = torch.device(self.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
        tokenizer = AutoTokenizer.from_pretrained(
            self.base_model_dir, local_files_only=True, trust_remote_code=False,
        )
        model = AutoModelForCausalLM.from_pretrained(
            self.base_model_dir, local_files_only=True, trust_remote_code=False, dtype=dtype,
        )
        model.to(device)
        return torch, tokenizer, model, device

    def _write_checkpoint(self, domain: str, metadata: dict, weights: bytes) -> None:
        destination = self._checkpoint_path(domain)
        with self._state_lock:
            self.weights_dir.mkdir(parents=True, exist_ok=True)
            temporary = None
            try:
                with NamedTemporaryFile(dir=self.weights_dir, suffix=".tmp", delete=False) as handle:
                    temporary = Path(handle.name)
                    with ZipFile(handle, "w") as archive:
                        archive.writestr("metadata.json", json.dumps(metadata, ensure_ascii=False))
                        archive.writestr("adapter.safetensors", weights)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, destination)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)

    def train(self, domain: str, samples: list[dict]) -> dict:
        domain = self._domain(domain)
        unique = {}
        for sample in samples:
            target = sample.get("reason") if isinstance(sample, dict) else None
            if not isinstance(target, str) or not target.strip():
                continue
            fields = _evidence_fields(sample)
            key = json.dumps(
                {name: sample[name] for name in (
                    "text", "label", "category", "purpose", "sharing", "owner", "policy_references", "policies",
                ) if name in sample},
                ensure_ascii=False,
                sort_keys=True,
            )
            unique.setdefault(key, (fields, target.strip()))
        if len(unique) < self.min_samples:
            raise ReasonLearningError(
                "insufficient_samples", f"至少需要 {self.min_samples} 条资产证据不同且理由非空的人工审核记录。",
            )
        with self._work_lock:
            base_signature = self._require_base()
            try:
                metadata, weights = self._fit(list(unique.values()))
                if self._base_signature() != base_signature:
                    raise ReasonLearningError("base_model_changed", "训练期间理由基座模型已变更，请重试。")
                self._write_checkpoint(domain, {
                    **metadata,
                    "format": ADAPTER_FORMAT,
                    "knowledge_base": domain,
                    "base_signature": base_signature,
                    "sample_count": len(unique),
                    "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                }, weights)
            except ReasonLearningError:
                raise
            except (OSError, RuntimeError, ValueError, ImportError, TypeError) as exc:
                raise ReasonLearningError("training_failed", "理由模型训练失败，原有适配器已保留。") from exc
        return self.status(domain)

    def _fit(self, examples: list[tuple[dict, str]]) -> tuple[dict, bytes]:
        from safetensors.torch import save

        torch, tokenizer, model, device = self._load_base()
        adapters = _attach_lora(model, torch)
        model.train()
        optimizer = torch.optim.AdamW(adapters.values(), lr=0.001)
        encoded = []
        for evidence, reason in examples:
            prompt = _prompt_ids(tokenizer, evidence)
            reason_ids = tokenizer.encode(reason.replace("<|", "＜|"), add_special_tokens=False)[:REASON_TOKENS - 1]
            if not reason_ids:
                raise ReasonLearningError("invalid_input", "有审核理由无法编码，请检查人工审核内容。")
            completion = [*reason_ids, tokenizer.eos_token_id]
            encoded.append((prompt + completion, [-100] * len(prompt) + completion))

        losses = []
        rng = Random(0)
        epochs = min(6, max(1, 160 // len(encoded)))
        for _ in range(epochs):
            rng.shuffle(encoded)
            for tokens, labels in encoded:
                optimizer.zero_grad(set_to_none=True)
                output = model(
                    input_ids=torch.tensor([tokens], device=device),
                    labels=torch.tensor([labels], device=device),
                    use_cache=False,
                )
                loss = float(output.loss.detach())
                if not isfinite(loss):
                    raise ReasonLearningError("training_failed", "理由模型训练出现非有限损失，原有适配器已保留。")
                output.loss.backward()
                torch.nn.utils.clip_grad_norm_(list(adapters.values()), 1.0, error_if_nonfinite=True)
                optimizer.step()
                losses.append(loss)
        weights = save({name: tensor.detach().cpu().contiguous() for name, tensor in adapters.items()})
        return {"optimizer_steps": len(losses), "training_loss": round(sum(losses) / len(losses), 4)}, weights

    def generate(self, domain: str, evidence: dict) -> str:
        from_context = _evidence_fields(evidence)
        domain = self._domain(domain)
        with self._work_lock:
            metadata, weights = self._read_checkpoint(domain, tensors=True)
            if metadata.get("base_signature") != self._require_base(metadata["format"]):
                raise ReasonLearningError("base_model_changed", "理由基座模型已变更，请重新训练当前知识库。")
            try:
                return self._generate(from_context, weights)
            except ReasonLearningError:
                raise
            except (OSError, RuntimeError, ValueError, ImportError, TypeError) as exc:
                raise ReasonLearningError("generation_failed", "理由生成失败，请检查本地模型或重新训练。") from exc

    def _generate(self, evidence: dict, weights: bytes) -> str:
        from safetensors.torch import load

        torch, tokenizer, model, device = self._load_base()
        adapters = _attach_lora(model, torch)
        try:
            saved = load(weights)
        except Exception as exc:
            raise ReasonLearningError("adapter_invalid", "理由适配器权重无法读取，请重新训练。") from exc
        if set(saved) != set(adapters) or any(saved[name].shape != param.shape for name, param in adapters.items()):
            raise ReasonLearningError("adapter_invalid", "理由适配器与基座模型不兼容，请重新训练。")
        model.eval()
        prompt = _prompt_ids(tokenizer, evidence)
        with torch.inference_mode():
            for name, param in adapters.items():
                param.copy_(saved[name])
            inputs = torch.tensor([prompt], device=device)
            generated = model.generate(
                input_ids=inputs,
                attention_mask=torch.ones_like(inputs),
                max_new_tokens=REASON_TOKENS,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
            )
        result = tokenizer.decode(generated[0, len(prompt):], skip_special_tokens=True).strip()
        if not result:
            raise ReasonLearningError("generation_failed", "模型未生成有效理由，请人工填写。")
        return result

    def reset(self, domain: str | None = None) -> None:
        with self._work_lock, self._state_lock:
            if domain is not None:
                self._checkpoint_path(self._domain(domain)).unlink(missing_ok=True)
                return
            for path in self.weights_dir.glob("reason-*.zip"):
                if re.fullmatch(r"reason-[0-9a-f]{64}\.zip", path.name):
                    path.unlink(missing_ok=True)
