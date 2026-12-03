import unittest

from tools.evaluate_model_release import evaluate


def row(level):
    return {
        "asset_id": f"held-{level}", "text": f"独立测试材料 {level}", "rule_version": "企业 v1",
        "truth_label": f"L{level}", "truth_reviewed_by": "测试复核员", "policy_reference": "制度条款",
        "baseline_label": f"L{level}", "candidate_label": f"L{level}",
        "baseline_review": "true", "candidate_review": "true",
    }


class ReleaseEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.training = [{"asset_id": "training", "text": "已使用训练记录"}]
        self.holdout = [row(level) for level in range(1, 5)]

    def test_correction_with_no_regressions_passes(self):
        self.holdout[2]["baseline_label"] = "L2"
        result = evaluate(self.training, self.holdout, rule_version="企业 v1")
        self.assertTrue(result["passed"])
        self.assertEqual(result["baseline"]["high_risk_undergrades"], 1)
        self.assertEqual(result["candidate"]["incorrect"], 0)

    def test_new_high_risk_undergrade_blocks_release_even_if_other_labels_improve(self):
        self.holdout[0]["baseline_label"] = "L2"
        self.holdout[1]["baseline_label"] = "L1"
        self.holdout[3]["candidate_label"] = "L3"
        result = evaluate(self.training, self.holdout, rule_version="企业 v1")
        self.assertFalse(result["passed"])
        self.assertEqual(result["new_high_risk_undergrades"], 1)

    def test_training_asset_or_text_is_rejected_as_holdout(self):
        for field, value in self.training[0].items():
            with self.subTest(field=field):
                duplicate = [{**self.holdout[0], field: value}, *self.holdout[1:]]
                with self.assertRaisesRegex(ValueError, "训练"):
                    evaluate(self.training, duplicate, rule_version="企业 v1")

    def test_worsening_an_existing_high_risk_undergrade_blocks_release(self):
        self.holdout[0]["baseline_label"] = "L2"
        self.holdout[3].update(baseline_label="L3", candidate_label="L1")
        result = evaluate(self.training, self.holdout, rule_version="企业 v1")
        self.assertFalse(result["passed"])
        self.assertEqual(result["new_high_risk_undergrades"], 1)

    def test_reason_gate_blocks_new_unverified_facts(self):
        rating = {
            "baseline_reason_facts_ok": "true", "baseline_reason_clauses_ok": "true",
            "candidate_reason_facts_ok": "true", "candidate_reason_clauses_ok": "true",
        }
        rows = [{**item, **rating} for item in self.holdout]
        rows[0]["baseline_reason_clauses_ok"] = "false"
        rows[1]["candidate_reason_facts_ok"] = "false"
        self.assertFalse(evaluate(self.training, rows, rule_version="企业 v1", target="reason")["passed"])

