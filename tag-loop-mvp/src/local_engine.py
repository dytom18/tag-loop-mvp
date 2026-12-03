"""Local decision engine adapters for the text-tagging MVP.

JEV is a small, CPU-only typed decision model. It is deliberately not used as
an LLM: the application sends a document plus a fixed multiple-choice question
and receives calibrated answer probabilities.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
JEV_EXE = ROOT / "vendor" / "jev" / "bin" / "jev" / "jev.exe"
JEV_MODEL_DIR = ROOT / "vendor" / "jev" / "model" / "model"
JEV_RUNTIME_PATH = ROOT / "data" / "jev.runtime.json"

LABEL_DESCRIPTIONS = {
    "L1 公开": (
        "公开目录、公告、商品介绍或服务政策。任何人都可以合法获取，"
        "且不包含可识别到个人的信息。"
    ),
    "L2 内部": (
        "内部运营、项目、部门、库存、财务汇总或业务指标。仅限组织内部使用，"
        "但通常不直接包含个人敏感信息。"
    ),
    "L3 敏感": (
        "包含姓名、手机号、邮箱、住址、联系人、出生日期、薪资、绩效等个人信息，"
        "泄露后可能造成骚扰或权益影响。"
    ),
    "L4 核心": (
        "包含身份证号、银行卡号、密码、密钥、令牌、生物特征、完整病历、"
        "诊断处方或管理员凭据等高危信息。"
    ),
}

EVIDENCE_PATTERNS = [
    ("身份标识", re.compile(r"身份证|证件号|公民身份号码|护照号|实名信息")),
    ("密钥凭据", re.compile(r"密码|口令|私钥|密钥|令牌|凭据|token|secret|password", re.I)),
    ("金融账户", re.compile(r"银行卡|信用卡|支付卡|工资卡|银行账号|账户余额")),
    ("医疗健康", re.compile(r"病历|诊断|处方|检验报告|健康档案|疾病|病情")),
    ("生物特征", re.compile(r"人脸|指纹|声纹|虹膜|生物特征|生物识别")),
    ("联系方式", re.compile(r"手机号|手机号码|联系电话|电话号码|电子邮箱|邮箱")),
    ("地址信息", re.compile(r"家庭住址|详细地址|收货地址|居住地址|联系地址")),
    ("人事信息", re.compile(r"薪资|工资|绩效|出生日期|紧急联系人")),
    (
        "内部业务",
        re.compile(r"营收|收入|经营指标|订单金额|库存|供应商|项目|部门|预算|成本"),
    ),
    ("公开信息", re.compile(r"(?<!不)(?<!未)(?<!不得)(?<!禁止)(?<!严禁)公开|公告|商品介绍|产品说明|服务政策|常见问题")),
]

RISK_BY_EVIDENCE = {
    "身份标识": "L4 核心",
    "密钥凭据": "L4 核心",
    "金融账户": "L4 核心",
    "医疗健康": "L4 核心",
    "生物特征": "L4 核心",
    "联系方式": "L3 敏感",
    "地址信息": "L3 敏感",
    "人事信息": "L3 敏感",
    "内部业务": "L2 内部",
    "公开信息": "L1 公开",
}

# Only remove the terms governed by an explicit absence statement. Access
# restrictions such as "不公开" and "未脱敏" are not evidence of absence.
_SENSITIVE_EVIDENCE_TERMS = "|".join(
    f"(?:{pattern.pattern})"
    for name, pattern in EVIDENCE_PATTERNS
    if RISK_BY_EVIDENCE[name] in {"L3 敏感", "L4 核心"}
)
_NEGATED_TERM = (
    r"\s*(?:任何|实际的|真实的|个人的?|本人的?|自然人(?:的)?)?\s*"
    rf"(?:{_SENSITIVE_EVIDENCE_TERMS}|联系方式|身份号码|个人信息|敏感信息)(?:号码?)?"
)
_ABSENT_EVIDENCE = re.compile(
    r"(?P<double_negative>(?:并不是说|不是说|并不是|不是|并非|绝非|不得|不能|不可|不代表|不等于)\s*)?"
    r"(?:(?:未|没有|不)(?:记录|包含|含有|含|保存|存储|存放|收集|采集|留存|展示|显示|录入)"
    r"|(?:无需|无须|不需要)(?:提供|提交|填写|上传|出示))"
    rf"{_NEGATED_TERM}(?:\s*(?:、|以及|和|及|或|与){_NEGATED_TERM})*"
    r"(?=\s*(?:[，,。！？；;、.\n]|$|(?:但|却|仍|另有|并保留|并保存)))",
    re.IGNORECASE,
)


class EngineUnavailable(RuntimeError):
    """Raised when the optional local binary cannot be started."""


def _positive_evidence_text(text: str) -> str:
    return _ABSENT_EVIDENCE.sub(
        lambda match: match[0] if match["double_negative"] else " ",
        str(text or ""),
    )


def extract_evidence(text: str) -> list[dict]:
    """Return deterministic, explainable clues that complement the ML model."""
    evidence = []
    positive_text = _positive_evidence_text(text)
    for name, pattern in EVIDENCE_PATTERNS:
        matches = pattern.findall(positive_text)
        if not matches:
            continue
        evidence.append(
            {
                "name": name,
                "count": len(matches),
                "suggested_label": RISK_BY_EVIDENCE[name],
            }
        )
    return evidence


def split_long_text(text: str, max_chars: int = 5200) -> list[dict]:
    """Split Chinese long text near sentence boundaries with a small overlap."""
    clean = re.sub(r"\r\n?", "\n", str(text or "")).strip()
    if not clean:
        return []
    if len(clean) <= max_chars:
        return [{"index": 1, "text": clean, "start": 0, "end": len(clean)}]

    chunks: list[dict] = []
    start = 0
    while start < len(clean):
        hard_end = min(start + max_chars, len(clean))
        end = hard_end
        if hard_end < len(clean):
            boundary_floor = start + int(max_chars * 0.65)
            candidates = [
                clean.rfind(mark, boundary_floor, hard_end)
                for mark in ("\n", "。", "！", "？", "；", ". ", "! ", "? ")
            ]
            best = max(candidates)
            if best >= boundary_floor:
                end = best + 1
        chunk = clean[start:end].strip()
        if chunk:
            chunks.append(
                {
                    "index": len(chunks) + 1,
                    "text": chunk,
                    "start": start,
                    "end": end,
                }
            )
        if end >= len(clean):
            break
        start = max(end - 180, start + 1)
    return chunks


def _label_description(label: str) -> str:
    return LABEL_DESCRIPTIONS.get(
        label,
        f"人工定义的分类“{label}”；按标签名称及其业务含义判断。",
    )


class JevDecisionEngine:
    """Lazily start and call the bundled JEV CPU decision server."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8017",
        executable: Path = JEV_EXE,
        model_dir: Path = JEV_MODEL_DIR,
        runtime_path: Path = JEV_RUNTIME_PATH,
    ):
        self.base_url = base_url.rstrip("/")
        self.executable = Path(executable)
        self.model_dir = Path(model_dir)
        self.runtime_path = Path(runtime_path)
        self._start_lock = threading.Lock()
        self._last_health: tuple[float, dict | None] = (0.0, None)

    def health(self, cache_seconds: float = 1.0) -> dict | None:
        checked_at, cached = self._last_health
        if time.monotonic() - checked_at < cache_seconds:
            return cached
        try:
            with urllib.request.urlopen(
                f"{self.base_url}/health", timeout=2
            ) as response:
                payload = json.loads(response.read().decode("utf-8"))
            self._last_health = (time.monotonic(), payload)
            return payload
        except (OSError, ValueError, urllib.error.URLError):
            self._last_health = (time.monotonic(), None)
            return None

    def status(self) -> dict:
        health = self.health(cache_seconds=0)
        return {
            "name": "JEV CPU 快判",
            "available": self.executable.exists() and self.model_dir.exists(),
            "running": health is not None,
            "model": health.get("model") if health else None,
            "device": (
                health.get("engine", {}).get("device") if health else "cpu"
            ),
            "binary": str(self.executable),
        }

    def ensure_ready(self, timeout: float = 24.0) -> dict:
        health = self.health(cache_seconds=0)
        if health:
            return health
        if not self.executable.exists():
            raise EngineUnavailable(f"未找到 JEV 可执行文件：{self.executable}")
        if not self.model_dir.exists():
            raise EngineUnavailable(f"未找到 JEV 模型目录：{self.model_dir}")

        with self._start_lock:
            health = self.health(cache_seconds=0)
            if health:
                return health
            creation_flags = (
                subprocess.CREATE_NO_WINDOW
                if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW")
                else 0
            )
            process = subprocess.Popen(
                [
                    str(self.executable),
                    "serve",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "8017",
                    "--model-dir",
                    os.path.relpath(self.model_dir, self.executable.parent),
                    "--threads",
                    os.environ.get("TAGLOOP_JEV_THREADS", "4"),
                ],
                cwd=str(self.executable.parent),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creation_flags,
            )
            self.runtime_path.parent.mkdir(parents=True, exist_ok=True)
            self.runtime_path.write_text(
                json.dumps(
                    {
                        "pid": process.pid,
                        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                        "url": self.base_url,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                health = self.health(cache_seconds=0)
                if health:
                    return health
                if process.poll() is not None:
                    break
                time.sleep(0.35)
            if process.poll() is None:
                process.terminate()
            self.runtime_path.unlink(missing_ok=True)
            raise EngineUnavailable("JEV 本地引擎启动超时，请查看日志或减少线程数。")

    def _request(self, payload: dict) -> dict:
        request = urllib.request.Request(
            f"{self.base_url}/v1/systemone",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=75) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise EngineUnavailable(f"JEV 请求失败（HTTP {exc.code}）：{detail}") from exc
        except (OSError, ValueError, urllib.error.URLError) as exc:
            raise EngineUnavailable(f"JEV 请求失败：{exc}") from exc

    @staticmethod
    def _examples_text(examples: list[dict] | None, max_examples: int = 6) -> str:
        if not examples:
            return ""
        rows = []
        for item in examples[:max_examples]:
            text = re.sub(r"\s+", " ", str(item.get("text", ""))).strip()
            if not text:
                continue
            rows.append(f"- 人工确认“{item['label']}”：{text[:220]}")
        if not rows:
            return ""
        return (
            "以下案例已经由人工确认。相似案例应优先借鉴，但如果当前文本出现"
            "更高风险信息，仍按最高风险级别判断：\n"
            + "\n".join(rows)
        )

    def predict(
        self,
        text: str,
        labels: list[str],
        title: str = "",
        examples: list[dict] | None = None,
        instructions: str | None = None,
        criteria: dict[str, str] | None = None,
        entity_hints: list[dict] | None = None,
    ) -> dict:
        started = time.perf_counter()
        self.ensure_ready()
        chunks = split_long_text(text)
        if not chunks:
            raise ValueError("文本不能为空")
        evidence = extract_evidence(text)
        evidence_names = "、".join(item["name"] for item in evidence) or "未命中显式规则"
        example_text = self._examples_text(examples)
        entity_hints = entity_hints or []

        criteria = criteria or {label: _label_description(label) for label in labels}
        question = instructions or (
            "请判断这段数据文本应归入哪个数据分类分级。考虑整段语义而不是只匹配"
            "单个词；若同时存在多个级别，按可能造成的最高风险判断。"
            "这是数据治理辅助判断，不是法律结论。"
        )
        if example_text:
            question += "\n" + example_text

        entity_text = ""
        if entity_hints:
            entity_lines = [
                f"- {item.get('label', '实体')}：{item.get('value', '已识别')}"
                for item in entity_hints[:12]
            ]
            entity_text = "规则识别实体：\n" + "\n".join(entity_lines)

        chunk_results = []
        weighted = defaultdict(float)
        total_weight = 0
        for chunk in chunks:
            state = (
                f"文档标题：{title or '未命名'}\n"
                f"全文规则线索：{evidence_names}\n"
                f"{entity_text + chr(10) if entity_text else ''}"
                f"当前片段 {chunk['index']}/{len(chunks)}：\n{chunk['text']}"
            )
            response = self._request(
                {
                    "model": "jev-latest",
                    "state": state,
                    "questions": {
                        "level": {
                            "type": "choice",
                            "instructions": question,
                            "criteria": criteria,
                        }
                    },
                }
            )
            answer = response.get("answers", {}).get("level", {})
            probabilities = {
                label: float(answer.get("probabilities", {}).get(label, 0.0))
                for label in labels
            }
            weight = max(1, len(chunk["text"]))
            for label, probability in probabilities.items():
                weighted[label] += probability * weight
            total_weight += weight
            chunk_results.append(
                {
                    "index": chunk["index"],
                    "label": answer.get("choice"),
                    "confidence": float(answer.get("confidence") or 0.0),
                    "chars": len(chunk["text"]),
                    "excerpt": chunk["text"][:120],
                }
            )

        probabilities = {
            label: round(weighted[label] / total_weight, 6)
            for label in labels
        } if total_weight else {label: 0.0 for label in labels}

        high_risk_labels = [label for label in labels if label in {"L3 敏感", "L4 核心"}]
        high_risk_probability = sum(probabilities.get(label, 0.0) for label in high_risk_labels)
        selected = max(labels, key=lambda label: probabilities.get(label, 0.0))
        if high_risk_labels and high_risk_probability >= 0.45:
            selected = max(high_risk_labels, key=lambda label: probabilities.get(label, 0.0))

        label_order = {label: index for index, label in enumerate(labels)}
        evidence_labels = {
            item["suggested_label"]
            for item in evidence
            if item["suggested_label"] in labels
        }
        evidence_labels.update(
            item["suggested_label"]
            for item in entity_hints
            if item.get("suggested_label") in labels
        )
        rule_override = False
        if evidence_labels:
            safest = max(evidence_labels, key=lambda label: label_order[label])
            if label_order[safest] > label_order[selected]:
                selected = safest
                rule_override = True

        confidence = probabilities.get(selected, 0.0)
        return {
            "label": selected,
            "confidence": round(float(confidence), 6),
            "probabilities": probabilities,
            "engine": "JEV CPU 快判",
            "engine_id": "jev",
            "model": "jevos-v5",
            "chunks": chunk_results,
            "evidence": evidence,
            "entities": entity_hints,
            "examples_used": min(len(examples or []), 6),
            "risk_override": rule_override,
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
            "long_text": len(text) > 5200,
        }
