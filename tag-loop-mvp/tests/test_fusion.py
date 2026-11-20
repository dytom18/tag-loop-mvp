from __future__ import annotations

import unittest

from src.entity_extractor import classify_entity_type
from src.fusion import assess_single_prediction, fuse_predictions


LABELS = ["L1 公开", "L2 内部", "L3 敏感", "L4 核心"]


class FusionTests(unittest.TestCase):
    def test_high_risk_evidence_overrides_model_consensus(self):
        result = fuse_predictions(
            candidates=[
                {
                    "engine_id": "jev",
                    "label": "L1 公开",
                    "confidence": 0.92,
                    "probabilities": {
                        "L1 公开": 0.92,
                        "L2 内部": 0.04,
                        "L3 敏感": 0.03,
                        "L4 核心": 0.01,
                    },
                }
            ],
            labels=LABELS,
            rule_evidence=[
                {
                    "name": "身份标识",
                    "suggested_label": "L4 核心",
                }
            ],
        )
        self.assertEqual(result["label"], "L4 核心")
        self.assertTrue(result["fusion"]["risk_override"])
        self.assertEqual(result["fusion"]["route"], "risk_guardrail")

    def test_model_disagreement_gets_high_review_priority(self):
        result = fuse_predictions(
            candidates=[
                {
                    "engine_id": "jev",
                    "label": "L1 公开",
                    "confidence": 0.82,
                    "probabilities": {
                        "L1 公开": 0.82,
                        "L2 内部": 0.10,
                        "L3 敏感": 0.05,
                        "L4 核心": 0.03,
                    },
                },
                {
                    "engine_id": "lightweight",
                    "label": "L2 内部",
                    "confidence": 0.81,
                    "probabilities": {
                        "L1 公开": 0.08,
                        "L2 内部": 0.81,
                        "L3 敏感": 0.08,
                        "L4 核心": 0.03,
                    },
                },
                {
                    "engine_id": "online",
                    "label": "L3 敏感",
                    "confidence": 0.71,
                    "probabilities": {
                        "L1 公开": 0.05,
                        "L2 内部": 0.12,
                        "L3 敏感": 0.71,
                        "L4 核心": 0.12,
                    },
                },
            ],
            labels=LABELS,
        )
        self.assertGreaterEqual(result["fusion"]["review_priority"], 0.38)
        self.assertIn(
            "多个模型的判断不一致",
            result["fusion"]["review_reasons"],
        )

    def test_adapter_abstention_forces_human_review_signal(self):
        result = fuse_predictions(
            candidates=[
                {
                    "engine_id": "neural",
                    "label": "L3 敏感",
                    "confidence": 0.56,
                    "margin": 0.05,
                    "abstain": True,
                    "probabilities": {
                        "L1 公开": 0.05,
                        "L2 内部": 0.10,
                        "L3 敏感": 0.56,
                        "L4 核心": 0.29,
                    },
                }
            ],
            labels=LABELS,
        )
        self.assertIn(
            "知识库适配器置信度不足并要求转人工",
            result["fusion"]["review_reasons"],
        )
        self.assertIn(result["fusion"]["priority_level"], {"P0", "P1"})

    def test_assess_single_prediction_does_not_replace_engine(self):
        metadata = assess_single_prediction(
            prediction={
                "label": "L2 内部",
                "confidence": 0.64,
                "probabilities": {
                    "L1 公开": 0.08,
                    "L2 内部": 0.64,
                    "L3 敏感": 0.20,
                    "L4 核心": 0.08,
                },
            },
            labels=LABELS,
            rule_evidence=[
                {
                    "name": "身份标识",
                    "suggested_label": "L4 核心",
                }
            ],
        )
        self.assertEqual(metadata["selected_label"], "L2 内部")
        self.assertIn(metadata["priority_level"], {"P0", "P1", "P2"})

    def test_public_hotline_is_not_personal_phone(self):
        label, risk = classify_entity_type("手机号", "400-800-1234")
        self.assertEqual(label, "公开客服热线")
        self.assertEqual(risk, "L1 公开")

        label, risk = classify_entity_type("手机号", "13800138000")
        self.assertEqual(label, "手机号")
        self.assertEqual(risk, "L3 敏感")


if __name__ == "__main__":
    unittest.main()
