"""Deterministic sensitive-format detection and masked sample category hints."""

import re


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


def extract_rule_entities(text: str) -> list[dict]:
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
                    "source": "rule",
                }
            )
    return entities


def scan_sample_categories(sample: str) -> list[str]:
    """Return format-based category hints, without exposing sample values."""
    if PUBLIC_HOTLINE_PATTERN.fullmatch(sample.strip()):
        return ["公开客服热线"]
    return sorted({entity["label"] for entity in extract_rule_entities(sample)})
