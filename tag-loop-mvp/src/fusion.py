"""Deterministic multi-model arbitration and active-review prioritization."""

from __future__ import annotations

from collections import Counter, defaultdict


ENGINE_WEIGHTS = {
    "jev": 0.45,
    "neural": 0.40,
    "lightweight": 0.32,
    "online": 0.25,
}

ENGINE_NAMES = {
    "jev": "JEV",
    "neural": "知识库适配器",
    "lightweight": "批处理模型",
    "online": "在线学习器",
}


def _severity(label: str, labels: list[str]) -> int:
    try:
        return labels.index(label)
    except ValueError:
        return -1


def _distribution(candidate: dict, labels: list[str]) -> dict[str, float]:
    label = str(candidate.get("label", ""))
    confidence = max(0.0, min(float(candidate.get("confidence") or 0.0), 1.0))
    raw = candidate.get("probabilities") or {}
    values = {
        item: max(0.0, float(raw.get(item, 0.0) or 0.0))
        for item in labels
    }
    total = sum(values.values())
    if total > 0:
        return {item: value / total for item, value in values.items()}

    if label not in labels:
        return {item: 1.0 / len(labels) for item in labels}
    remaining = max(0.0, 1.0 - confidence)
    other_count = max(1, len(labels) - 1)
    return {
        item: confidence if item == label else remaining / other_count
        for item in labels
    }


def _case_signal(examples: list[dict], labels: list[str]) -> dict:
    votes: dict[str, float] = defaultdict(float)
    useful = [
        item
        for item in examples
        if item.get("label") in labels
        and float(item.get("similarity") or 0.0) >= 0.18
    ]
    for item in useful:
        similarity = float(item["similarity"])
        votes[item["label"]] += similarity * similarity

    if not votes:
        return {
            "recommended_label": None,
            "confidence": 0.0,
            "agreement": 0.0,
            "top_similarity": 0.0,
            "conflict": False,
            "case_count": len(useful),
        }

    best_label, best_weight = max(votes.items(), key=lambda item: item[1])
    total = sum(votes.values())
    agreement = best_weight / total if total else 0.0
    top_similarity = max(float(item["similarity"]) for item in useful)
    confidence = 0.55 * top_similarity + 0.45 * agreement
    conflict = len(votes) > 1 and agreement < 0.7
    recommended = (
        best_label
        if not conflict and confidence >= 0.62 and top_similarity >= 0.48
        else None
    )
    return {
        "recommended_label": recommended,
        "confidence": round(confidence, 4),
        "agreement": round(agreement, 4),
        "top_similarity": round(top_similarity, 4),
        "conflict": conflict,
        "case_count": len(useful),
    }


def _evidence_floor(
    rule_evidence: list[dict],
    uie_entities: list[dict],
    labels: list[str],
) -> dict | None:
    options = []
    for item in rule_evidence:
        label = item.get("suggested_label")
        if label in labels:
            options.append(
                {
                    "label": label,
                    "source": item.get("name") or "规则证据",
                    "kind": "rule",
                }
            )
    for item in uie_entities:
        label = item.get("suggested_label")
        if label in labels:
            options.append(
                {
                    "label": label,
                    "source": item.get("label") or "实体证据",
                    "kind": "entity",
                }
            )
    if not options:
        return None
    return max(options, key=lambda item: _severity(item["label"], labels))


def fuse_predictions(
    *,
    candidates: list[dict],
    labels: list[str],
    rule_evidence: list[dict] | None = None,
    uie_entities: list[dict] | None = None,
    examples: list[dict] | None = None,
    apply_case_boost: bool = True,
    enforce_evidence: bool = True,
) -> dict:
    """Fuse model probabilities with reviewed cases and safety evidence."""
    usable = [
        item
        for item in candidates
        if item.get("label") in labels
    ]
    if not usable:
        raise ValueError("没有可融合的模型输出")

    scores: dict[str, float] = defaultdict(float)
    effective_weight = 0.0
    model_votes = []
    for candidate in usable:
        engine_id = str(candidate.get("engine_id") or "unknown")
        confidence = max(
            0.0,
            min(float(candidate.get("confidence") or 0.0), 1.0),
        )
        weight = ENGINE_WEIGHTS.get(engine_id, 0.2)
        weight *= 0.65 + 0.35 * confidence
        effective_weight += weight
        distribution = _distribution(candidate, labels)
        for label, probability in distribution.items():
            scores[label] += weight * probability
        model_votes.append(
            {
                "engine_id": engine_id,
                "engine": ENGINE_NAMES.get(engine_id, engine_id),
                "label": candidate["label"],
                "confidence": round(confidence, 4),
                "margin": round(
                    float(candidate.get("margin") or 0.0),
                    4,
                ),
                "abstain": bool(candidate.get("abstain")),
            }
        )

    for label in labels:
        scores[label] /= max(effective_weight, 1e-9)

    floor = _evidence_floor(rule_evidence or [], uie_entities or [], labels)
    if floor:
        scores[floor["label"]] += 0.08
        total = sum(scores.values())
        scores = {
            label: scores.get(label, 0.0) / max(total, 1e-9)
            for label in labels
        }

    case_signal = _case_signal(examples or [], labels)
    if apply_case_boost and case_signal["recommended_label"]:
        scores[case_signal["recommended_label"]] += (
            case_signal["confidence"] * 0.34
        )
        total = sum(scores.values())
        scores = {
            label: scores.get(label, 0.0) / max(total, 1e-9)
            for label in labels
        }

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    selected_label, selected_probability = ranked[0]
    second_probability = ranked[1][1] if len(ranked) > 1 else 0.0

    risk_override = False
    if enforce_evidence and floor:
        floor_label = floor["label"]
        if _severity(floor_label, labels) >= 2 and (
            _severity(floor_label, labels)
            > _severity(selected_label, labels)
        ):
            selected_label = floor_label
            selected_probability = scores.get(selected_label, 0.0)
            risk_override = True

    model_labels = {item["label"] for item in model_votes}
    model_counts = Counter(item["label"] for item in model_votes)
    model_agreement = max(model_counts.values()) / len(model_votes)
    case_conflict = bool(
        case_signal["recommended_label"]
        and case_signal["recommended_label"] != selected_label
    )

    reasons: list[str] = []
    review_score = 0.0
    if len(model_labels) > 1:
        reasons.append("多个模型的判断不一致")
        review_score += 0.38
    if any(item.get("abstain") for item in model_votes):
        reasons.append("知识库适配器置信度不足并要求转人工")
        review_score += 0.35
    if selected_probability < 0.55:
        reasons.append("最终判断置信度偏低")
        review_score += 0.15
    if selected_probability - second_probability < 0.12:
        reasons.append("最高两个级别的概率接近")
        review_score += 0.15
    if case_conflict:
        reasons.append("相似人工案例与当前判断冲突")
        review_score += 0.20
    if risk_override:
        reasons.append("高风险证据触发安全升高")
        review_score += 0.12
    elif floor and floor["label"] not in model_labels:
        reasons.append("显式证据未得到所有模型支持")
        review_score += 0.10
    if (
        not case_signal["recommended_label"]
        and not floor
        and selected_probability < 0.75
    ):
        reasons.append("缺少可复用的案例或规则证据")
        review_score += 0.08
    if case_signal["recommended_label"] == selected_label:
        reasons.append("相似人工案例支持当前结论")
        review_score = max(0.0, review_score - 0.06)

    review_score = min(1.0, round(review_score, 4))
    if review_score >= 0.60:
        priority_level = "P0"
        recommended_action = "立即人工复核"
    elif review_score >= 0.38:
        priority_level = "P1"
        recommended_action = "优先人工复核"
    else:
        priority_level = "P2"
        recommended_action = "常规人工复核"

    if risk_override:
        route = "risk_guardrail"
        route_reason = "显式高风险证据优先于模型多数意见"
    elif (
        case_signal["recommended_label"] == selected_label
        and len(model_labels) > 1
    ):
        route = "case_resolution"
        route_reason = "用相似人工案例解决模型分歧"
    elif len(model_labels) == 1:
        route = "consensus"
        route_reason = "可用模型形成一致意见"
    elif case_signal["recommended_label"] == selected_label:
        route = "case_boosted"
        route_reason = "相似人工案例增强了当前候选"
    else:
        route = "weighted_arbitration"
        route_reason = "按模型可靠性、置信度和案例权重进行裁决"

    total_probability = sum(scores.values())
    probabilities = {
        label: round(
            scores.get(label, 0.0) / max(total_probability, 1e-9),
            6,
        )
        for label in labels
    }
    return {
        "label": selected_label,
        "confidence": round(float(selected_probability), 4),
        "probabilities": probabilities,
        "fusion": {
            "mode": "ensemble",
            "route": route,
            "route_reason": route_reason,
            "model_votes": model_votes,
            "model_agreement": round(model_agreement, 4),
            "case_signal": case_signal,
            "evidence_floor": floor,
            "risk_override": risk_override,
            "review_priority": review_score,
            "priority_level": priority_level,
            "review_reasons": reasons,
            "recommended_action": recommended_action,
        },
    }


def assess_single_prediction(
    *,
    prediction: dict,
    labels: list[str],
    rule_evidence: list[dict] | None = None,
    uie_entities: list[dict] | None = None,
    examples: list[dict] | None = None,
) -> dict:
    """Return review-priority metadata without changing a selected engine."""
    decision = fuse_predictions(
        candidates=[prediction],
        labels=labels,
        rule_evidence=rule_evidence,
        uie_entities=uie_entities,
        examples=examples,
        apply_case_boost=False,
        enforce_evidence=False,
    )
    return {
        **decision["fusion"],
        "mode": "single_engine",
        "selected_label": prediction.get("label"),
    }
