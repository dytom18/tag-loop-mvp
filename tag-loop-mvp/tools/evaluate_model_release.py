"""Compare frozen baseline and candidate outputs against confirmed, held-out assets."""

import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from math import isfinite
from pathlib import Path
import unicodedata


LABELS = ("L1 公开", "L2 内部", "L3 敏感", "L4 核心")
GRADE = {name: index for index, label in enumerate(LABELS, 1) for name in (label, f"L{index}")}
REQUIRED = (
    "asset_id", "text", "rule_version", "truth_label", "truth_reviewed_by", "policy_reference",
    "baseline_label", "candidate_label", "baseline_review", "candidate_review",
)
SIDES = ("baseline", "candidate")
TIMES = tuple(f"{side}_review_seconds" for side in SIDES)
REASON_FIELDS = tuple(f"{side}_reason_{check}_ok" for side in SIDES for check in ("facts", "clauses"))


def _value(row, field, number):
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"第 {number} 行缺少 {field}")
    return value.strip()


def _identity(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _flag(value, number):
    if value.lower() not in {"true", "false"}:
        raise ValueError(f"第 {number} 行应填写 true 或 false")
    return value.lower() == "true"


def _grade(value, number):
    if value not in GRADE:
        raise ValueError(f"第 {number} 行的级别应为 L1 到 L4")
    return GRADE[value]


def evaluate(training, holdout, *, rule_version, target="grade"):
    if not training or not holdout or not rule_version.strip() or target not in {"grade", "reason", "both"}:
        raise ValueError("需要训练清单、独立验收集和固定的制度版本")
    training_ids = {_identity(_value(r, "asset_id", n)) for n, r in enumerate(training, 2)}
    training_text = {_identity(_value(r, "text", n)) for n, r in enumerate(training, 2)}
    seen_ids, seen_text, grades = set(), set(), set()
    has_time = any(any(field in row for field in TIMES) for row in holdout)
    has_reasons = any(any(field in row for field in REASON_FIELDS) for row in holdout)
    if target in {"reason", "both"} and not has_reasons:
        raise ValueError("验收理由模型时需要填写两组的事实和条款检查结果")
    counts = {
        side: {"incorrect": 0, "high_risk_undergrades": 0, "review_count": 0,
               "review_seconds": 0.0 if has_time else None,
               "invalid_reasons": 0 if has_reasons else None}
        for side in SIDES
    }
    new_undergrades = new_bad_reasons = 0
    for number, row in enumerate(holdout, 2):
        fields = {field: _value(row, field, number) for field in REQUIRED}
        asset, text = (_identity(fields[key]) for key in ("asset_id", "text"))
        if asset in training_ids or text in training_text:
            raise ValueError(f"第 {number} 行与训练清单重复")
        if asset in seen_ids or text in seen_text:
            raise ValueError(f"第 {number} 行与验收集其他行重复，请按资产去重")
        if fields["rule_version"] != rule_version:
            raise ValueError(f"第 {number} 行的制度版本和本次验收不一致")
        seen_ids.add(asset)
        seen_text.add(text)
        truth = _grade(fields["truth_label"], number)
        grades.add(truth)
        predictions = {}
        reasons = {}
        for side, stats in counts.items():
            label = _grade(fields[f"{side}_label"], number)
            predictions[side] = label
            stats["incorrect"] += label != truth
            stats["high_risk_undergrades"] += truth >= 3 and label < truth
            stats["review_count"] += _flag(fields[f"{side}_review"], number)
            if has_time:
                seconds = float(_value(row, f"{side}_review_seconds", number))
                if not isfinite(seconds) or seconds < 0:
                    raise ValueError(f"第 {number} 行的审核耗时必须是非负数")
                stats["review_seconds"] += seconds
            if has_reasons:
                reasons[side] = tuple(
                    _flag(_value(row, f"{side}_reason_{check}_ok", number), number)
                    for check in ("facts", "clauses")
                )
                stats["invalid_reasons"] += not all(reasons[side])
        new_undergrades += truth >= 3 and predictions["candidate"] < min(truth, predictions["baseline"])
        if has_reasons:
            new_bad_reasons += any(was_valid and not is_valid
                                   for was_valid, is_valid in zip(reasons["baseline"], reasons["candidate"]))

    baseline, candidate = (counts[side] for side in SIDES)
    grade_checks = {
        "all_levels_covered": grades == {1, 2, 3, 4},
        "no_new_or_worsened_high_risk_undergrades": new_undergrades == 0,
        "errors_not_increased": candidate["incorrect"] <= baseline["incorrect"],
        "fewer_errors_or_less_measured_review_time": (
            candidate["incorrect"] < baseline["incorrect"]
            or has_time and candidate["review_seconds"] < baseline["review_seconds"]
        ),
    }
    reason_checks = None
    if has_reasons:
        reason_checks = {
            "no_new_fact_or_clause_errors": new_bad_reasons == 0,
            "fewer_invalid_reasons": candidate["invalid_reasons"] < baseline["invalid_reasons"],
        }
    passed = (target == "reason" or all(grade_checks.values()))
    if target != "grade":
        passed = passed and all(reason_checks.values())
    return {
        "target": target, "rule_version": rule_version, "records": len(holdout),
        "levels_covered": [f"L{n}" for n in sorted(grades)], "passed": passed,
        "new_high_risk_undergrades": new_undergrades, "new_reason_regressions": new_bad_reasons if has_reasons else None,
        **counts, "grade_checks": grade_checks, "reason_checks": reason_checks,
    }


def _read(path):
    raw = path.read_bytes()
    reader = csv.DictReader(StringIO(raw.decode("utf-8-sig")), strict=True)
    fields = reader.fieldnames
    if not fields or len(fields) != len(set(fields)):
        raise ValueError(f"{path.name} 缺少字段或字段重复")
    rows = list(reader)
    if any(None in row for row in rows):
        raise ValueError(f"{path.name} 有行超出了表头列数")
    return rows, sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--rule-version", required=True)
    parser.add_argument("--baseline-version", required=True)
    parser.add_argument("--candidate-version", required=True)
    parser.add_argument("--target", choices=("grade", "reason", "both"), default="grade")
    args = parser.parse_args()
    try:
        if not args.baseline_version.strip() or not args.candidate_version.strip():
            raise ValueError("请填入两组实际使用的模型版本")
        training, training_hash = _read(args.training)
        holdout, holdout_hash = _read(args.holdout)
        result = evaluate(training, holdout, rule_version=args.rule_version, target=args.target)
        result.update(
            training_sha256=training_hash, holdout_sha256=holdout_hash,
            baseline_version=args.baseline_version, candidate_version=args.candidate_version,
        )
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
