"""Optional local UIE entity extraction with a deterministic fallback."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import re
import threading
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PPNLP_HOME = ROOT / ".paddlenlp_home"
UIE_MODEL_DIR = (
    PPNLP_HOME / "taskflow" / "information_extraction" / "uie-tiny"
)

ENTITY_SCHEMA = [
    "姓名",
    "手机号",
    "身份证号",
    "地址",
    "电子邮箱",
    "银行卡号",
    "疾病",
    "密码或密钥",
]

ENTITY_RISK = {
    "姓名": "L3 敏感",
    "手机号": "L3 敏感",
    "公开客服热线": "L1 公开",
    "地址": "L3 敏感",
    "电子邮箱": "L3 敏感",
    "身份证号": "L4 核心",
    "银行卡号": "L4 核心",
    "疾病": "L4 核心",
    "密码或密钥": "L4 核心",
}

KEYWORD_PATTERN = re.compile(
    r"姓名|联系人|手机号|联系电话|身份证|证件号|地址|住址|邮箱|"
    r"银行卡|账号|诊断|疾病|病历|处方|密码|密钥|令牌",
    re.I,
)

PUBLIC_HOTLINE_PATTERN = re.compile(r"^(?:400|800)[\d\-\s]{5,}$")


def _mask(value: str) -> str:
    value = value.strip()
    if len(value) <= 4:
        return value[:1] + "*" * max(1, len(value) - 1)
    keep = min(3, len(value) // 4)
    return value[:keep] + "*" * max(2, len(value) - keep - 2) + value[-2:]


def classify_entity_type(label: str, value: str) -> tuple[str, str]:
    """Keep public corporate hotlines out of the personal-phone risk bucket."""
    compact = re.sub(r"\s+", "", value).strip()
    if label == "手机号" and PUBLIC_HOTLINE_PATTERN.fullmatch(compact):
        return "公开客服热线", "L1 公开"
    return label, ENTITY_RISK[label]


def _candidate_windows(text: str, max_windows: int = 8) -> tuple[list[str], bool]:
    matches = list(KEYWORD_PATTERN.finditer(text))
    windows = []
    for match in matches:
        start = max(0, match.start() - 100)
        end = min(len(text), match.end() + 180)
        window = text[start:end].strip()
        if window and window not in windows:
            windows.append(window)
        if len(windows) >= max_windows:
            break
    if windows:
        return windows, len(matches) > max_windows

    fallback = []
    for start in range(0, min(len(text), 1680), 420):
        if text[start : start + 420].strip():
            fallback.append(text[start : start + 420])
    return fallback[:4], len(text) > 1680


def _rule_entities(text: str) -> list[dict]:
    patterns = {
        "手机号": r"(?<!\d)1[3-9]\d{9}(?!\d)",
        "身份证号": r"(?<!\d)\d{17}[\dXx](?!\d)",
        "银行卡号": r"(?<!\d)\d{16,19}(?!\d)",
        "电子邮箱": r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}",
        "地址": r"[\u4e00-\u9fff]{2,12}(?:省|市|区|县)[\u4e00-\u9fff0-9号路街巷栋室-]{3,40}",
        "疾病": r"(?:诊断为|患有|疾病为)([\u4e00-\u9fff]{2,16})",
    }
    entities = []
    for label, pattern in patterns.items():
        for match in re.finditer(pattern, text):
            value = match.group(1) if match.lastindex else match.group(0)
            entities.append(
                {
                    "label": label,
                    "value": _mask(value),
                    "confidence": 0.55,
                    "suggested_label": ENTITY_RISK[label],
                    "source": "rule-fallback",
                }
            )
    return entities


class UIEEntityExtractor:
    def __init__(self, model_dir: Path = UIE_MODEL_DIR):
        self.model_dir = Path(model_dir)
        self.lock = threading.RLock()
        self.model = None
        self.tokenizer = None
        self.error: str | None = None
        self.loaded_at: str | None = None
        # Paddle dynamic graphs are not safe to reuse across Flask request
        # threads. Keep loading and inference on one dedicated worker thread.
        self.inference_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="uie-inference",
        )

    def available(self) -> bool:
        return (self.model_dir / "model_state.pdparams").exists()

    def status(self) -> dict:
        return {
            "name": "UIE 中文实体抽取",
            "available": self.available(),
            "running": self.model is not None and self.error is None,
            "model": "uie-tiny" if self.available() else None,
            "device": "cpu",
            "model_dir": str(self.model_dir),
            "error": self.error,
        }

    def _load(self) -> None:
        if self.model is not None:
            return
        if not self.available():
            raise FileNotFoundError(f"UIE model not found: {self.model_dir}")

        os.environ["PPNLP_HOME"] = str(PPNLP_HOME)
        import paddle
        from paddlenlp.transformers import AutoTokenizer, UIE
        from paddlenlp.utils.log import logger as paddle_logger

        paddle_logger.disable()
        paddle.set_device("cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        self.model = UIE.from_pretrained(str(self.model_dir))
        self.model.eval()
        self.loaded_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")

    def _extract_window(self, window: str) -> list[dict]:
        import paddle
        from paddlenlp.taskflow.utils import get_id_and_prob
        from paddlenlp.utils.tools import get_bool_ids_greater_than, get_span

        found = []
        for prompt in ENTITY_SCHEMA:
            encoded = self.tokenizer(
                text=[prompt],
                text_pair=[window],
                truncation=True,
                max_seq_len=384,
                pad_to_max_seq_len=True,
                return_attention_mask=True,
                return_position_ids=True,
                return_offsets_mapping=True,
                return_dict=True,
            )
            tensors = {
                key: paddle.to_tensor([encoded[key][0]])
                for key in (
                    "input_ids",
                    "token_type_ids",
                    "position_ids",
                    "attention_mask",
                )
            }
            with paddle.no_grad():
                start_prob, end_prob = self.model(**tensors)
            start_ids = get_bool_ids_greater_than(
                start_prob.numpy().tolist(),
                limit=0.5,
                return_prob=True,
            )
            end_ids = get_bool_ids_greater_than(
                end_prob.numpy().tolist(),
                limit=0.5,
                return_prob=True,
            )
            spans = get_span(start_ids[0], end_ids[0], with_prob=True)
            sentence_ids, probabilities = get_id_and_prob(
                spans,
                [list(offset) for offset in encoded["offset_mapping"][0]],
            )
            for (start, end), probability in zip(sentence_ids, probabilities):
                value = window[start:end].strip()
                if not value or value in {prompt, "无", "未提及"}:
                    continue
                entity_label, suggested_label = classify_entity_type(prompt, value)
                found.append(
                    {
                        "label": entity_label,
                        "value": _mask(value),
                        "confidence": round(float(probability), 4),
                        "suggested_label": suggested_label,
                        "source": "uie-tiny",
                    }
                )
        return found

    def _extract_windows(self, windows: list[str]) -> list[dict]:
        self._load()
        entities = []
        seen = set()
        for window in windows:
            for entity in self._extract_window(window):
                key = (entity["label"], entity["value"])
                if key in seen:
                    continue
                seen.add(key)
                entities.append(entity)
        return entities

    def _embed_texts(
        self,
        texts: list[str],
        max_length: int = 256,
    ) -> np.ndarray:
        import paddle

        self._load()
        encoded = self.tokenizer(
            text=list(texts),
            truncation=True,
            max_seq_len=max_length,
            pad_to_max_seq_len=True,
            return_attention_mask=True,
            return_position_ids=True,
            return_dict=True,
        )
        tensors = {
            key: paddle.to_tensor(encoded[key])
            for key in (
                "input_ids",
                "token_type_ids",
                "position_ids",
                "attention_mask",
            )
        }
        with paddle.no_grad():
            sequence_output, _ = self.model.ernie(
                input_ids=tensors["input_ids"],
                token_type_ids=tensors["token_type_ids"],
                position_ids=tensors["position_ids"],
                attention_mask=tensors["attention_mask"],
            )
            mask = paddle.unsqueeze(
                paddle.cast(tensors["attention_mask"], "float32"),
                axis=-1,
            )
            pooled = paddle.sum(sequence_output * mask, axis=1)
            pooled = pooled / paddle.clip(
                paddle.sum(mask, axis=1),
                min=1.0,
            )
            pooled = paddle.nn.functional.normalize(pooled, p=2, axis=1)
        return pooled.numpy().astype("float32")

    def embed_texts(
        self,
        texts: list[str],
        max_length: int = 256,
    ) -> np.ndarray:
        """Embed text with the frozen UIE ERNIE backbone."""
        clean = [str(text or "").strip() for text in texts]
        if not clean or not all(clean):
            raise ValueError("待向量化文本不能为空")
        with self.lock:
            try:
                vectors = self.inference_executor.submit(
                    self._embed_texts,
                    clean,
                    max_length,
                ).result()
                self.error = None
                return vectors
            except Exception as exc:
                self.error = str(exc)
                raise

    def extract(self, text: str, max_windows: int = 8) -> dict:
        started = time.perf_counter()
        windows, truncated = _candidate_windows(text, max_windows=max_windows)
        if not windows:
            return {
                "engine": "none",
                "model": None,
                "entities": [],
                "windows": 0,
                "truncated": False,
                "elapsed_ms": 0,
                "error": "文本为空",
            }

        with self.lock:
            try:
                entities = self.inference_executor.submit(
                    self._extract_windows,
                    windows,
                ).result()
                self.error = None
                engine = "uie-tiny"
                model = "uie-tiny"
            except Exception as exc:
                self.error = str(exc)
                entities = _rule_entities(text)
                engine = "rule-fallback"
                model = None

        return {
            "engine": engine,
            "model": model,
            "entities": entities[:32],
            "windows": len(windows),
            "truncated": truncated,
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
            "error": self.error,
        }
