"""Before/after report for human-review feedback in the production model."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score

from .app import HIGH_RISK_LABELS, build_pipeline, choose_prediction, enrich_metadata_features


ROOT = Path(__file__).resolve().parents[1]
RESULT_PATH = ROOT / "data" / "human_tuning_comparison.json"


def _snapshot(original, corrections, evaluate) -> str:
    payload = json.dumps(
        {"original": original, "corrections": corrections, "eval": evaluate},
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def _train(samples: list[dict], labels: list[str]):
    counts = {label: 0 for label in labels}
    for sample in samples:
        counts[sample["label"]] = counts.get(sample["label"], 0) + 1
    calibrated = (
        len(samples) >= 8 and min(counts.values()) >= 2
    )
    pipeline = build_pipeline(calibrated=calibrated)
    pipeline.fit(
        [enrich_metadata_features(item["text"]) for item in samples],
        [item["label"] for item in samples],
    )
    return pipeline


def _predict(pipeline, texts: list[str]) -> list[dict]:
    prepared = [enrich_metadata_features(text) for text in texts]
    probabilities = pipeline.predict_proba(prepared)
    output = []
    for row in probabilities:
        label, confidence = choose_prediction(pipeline.classes_, row)
        output.append({"label": label, "confidence": float(confidence)})
    return output


def _metrics(expected: list[str], predictions: list[dict]) -> dict:
    predicted = [item["label"] for item in predictions]
    actual_risk = [label in HIGH_RISK_LABELS for label in expected]
    predicted_risk = [label in HIGH_RISK_LABELS for label in predicted]
    actual_core = [label == "L4 核心" for label in expected]
    predicted_core = [label == "L4 核心" for label in predicted]
    return {
        "accuracy": float(accuracy_score(expected, predicted)),
        "macro_f1": float(
            f1_score(expected, predicted, average="macro", zero_division=0)
        ),
        "high_risk_recall": (
            float(
                sum(a and b for a, b in zip(actual_risk, predicted_risk))
                / sum(actual_risk)
            )
            if any(actual_risk)
            else None
        ),
        "core_recall": (
            float(
                sum(a and b for a, b in zip(actual_core, predicted_core))
                / sum(actual_core)
            )
            if any(actual_core)
            else None
        ),
    }


def run_human_tuning_comparison(
    original_training: list[dict],
    corrections: list[dict],
    evaluate: list[dict],
) -> dict:
    if not original_training:
        raise ValueError("没有原始训练数据")
    if not corrections:
        raise ValueError("还没有人工修正记录，请先完成字段审核")
    if not evaluate:
        raise ValueError("没有固定验证数据")

    labels = sorted(
        {
            sample["label"]
            for sample in original_training + corrections
        }
    )
    untuned = [
        {"text": item["text"], "label": item["label"]}
        for item in original_training
    ]
    tuned_by_text = {item["text"]: item for item in untuned}
    for item in corrections:
        tuned_by_text[item["text"]] = {
            "text": item["text"],
            "label": item["label"],
        }
    tuned = list(tuned_by_text.values())
    expected = [item["label"] for item in evaluate]
    eval_texts = [item["text"] for item in evaluate]

    start = time.perf_counter()
    before_pipeline = _train(untuned, labels)
    before_seconds = time.perf_counter() - start
    start = time.perf_counter()
    after_pipeline = _train(tuned, labels)
    after_seconds = time.perf_counter() - start

    before_predictions = _predict(before_pipeline, eval_texts)
    after_predictions = _predict(after_pipeline, eval_texts)
    before_metrics = _metrics(expected, before_predictions)
    after_metrics = _metrics(expected, after_predictions)

    eval_rows = []
    for item, truth, before, after in zip(
        evaluate,
        expected,
        before_predictions,
        after_predictions,
    ):
        eval_rows.append(
            {
                "text": item["text"],
                "source": item.get("source", ""),
                "truth": truth,
                "before": before,
                "after": after,
                "changed": before["label"] != after["label"],
            }
        )

    correction_texts = [item["text"] for item in corrections]
    correction_after = _predict(after_pipeline, correction_texts)
    correction_rows = []
    for item, predicted in zip(corrections, correction_after):
        correction_rows.append(
            {
                "text": item["text"],
                "source": item.get("source", ""),
                "original_machine": item.get("original_machine_label"),
                "human_label": item["label"],
                "after_model": predicted["label"],
                "before_correct": item.get("original_machine_label") == item["label"],
                "after_correct": predicted["label"] == item["label"],
            }
        )

    improved = sum(
        row["truth"] != row["before"]["label"]
        and row["truth"] == row["after"]["label"]
        for row in eval_rows
    )
    regressed = sum(
        row["truth"] == row["before"]["label"]
        and row["truth"] != row["after"]["label"]
        for row in eval_rows
    )
    delta = {
        key: (
            None
            if before_metrics[key] is None or after_metrics[key] is None
            else after_metrics[key] - before_metrics[key]
        )
        for key in ("accuracy", "macro_f1", "high_risk_recall", "core_recall")
    }
    result = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {
            "snapshot": _snapshot(original_training, corrections, evaluate),
            "baseline_train_samples": len(untuned),
            "correction_samples": len(corrections),
            "tuned_train_samples": len(tuned),
            "eval_samples": len(evaluate),
            "labels": labels,
        },
        "before": {
            **before_metrics,
            "name": "未学习人工修正",
            "train_seconds": round(before_seconds, 3),
        },
        "after": {
            **after_metrics,
            "name": "学习人工修正后",
            "train_seconds": round(after_seconds, 3),
        },
        "delta": delta,
        "summary": {
            "changed_eval_predictions": sum(row["changed"] for row in eval_rows),
            "improved_eval_predictions": improved,
            "regressed_eval_predictions": regressed,
            "corrections_learned_in_sample": sum(
                row["after_correct"] for row in correction_rows
            ),
        },
        "evaluation_rows": eval_rows,
        "corrections": correction_rows,
    }
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result
