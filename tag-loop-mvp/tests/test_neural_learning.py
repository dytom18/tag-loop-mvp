from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.neural_learning import NeuralKnowledgeLearner


def fake_encoder(texts: list[str]) -> np.ndarray:
    vectors = []
    for text in texts:
        if "公开" in text:
            vector = [1.0, 0.0, 0.0, 0.0]
        elif "内部" in text:
            vector = [0.0, 1.0, 0.0, 0.0]
        elif "手机" in text or "姓名" in text:
            vector = [0.0, 0.0, 1.0, 0.0]
        else:
            vector = [0.0, 0.0, 0.0, 1.0]
        vectors.append(vector)
    return np.asarray(vectors, dtype="float32")


class NeuralKnowledgeLearnerTests(unittest.TestCase):
    def test_disconnected_bge_skips_feedback_without_loading_old_heads(self):
        with tempfile.TemporaryDirectory() as temp:
            learner = NeuralKnowledgeLearner(Path(temp), None)
            self.assertFalse(learner.ready("CRM"))
            self.assertTrue(learner.learn("CRM", "审核样本", "L3 敏感")["skipped"])
            self.assertEqual(list(Path(temp).glob("*.joblib")), [])
            with self.assertRaisesRegex(ValueError, "BGE"):
                learner.adapt_domain("CRM", [("样本", "L3 敏感")])

    def test_domains_have_isolated_adapter_heads(self):
        with tempfile.TemporaryDirectory() as temp:
            learner = NeuralKnowledgeLearner(Path(temp), fake_encoder)
            learner.fit_domain(
                "政务数据",
                [
                    ("公开公告", "L1 公开"),
                    ("公开接口文档", "L1 公开"),
                    ("内部预算", "L2 内部"),
                    ("内部经营指标", "L2 内部"),
                ],
            )
            result = learner.predict("政务数据", "内部经营预算表")
            self.assertEqual(result["label"], "L2 内部")
            self.assertFalse(learner.ready("医疗数据"))

            learner.learn("医疗数据", "患者姓名和手机", "L3 敏感")
            self.assertTrue(learner.ready("医疗数据"))
            medical = learner.predict("医疗数据", "患者姓名")
            self.assertEqual(medical["label"], "L3 敏感")
            government = learner.predict("政务数据", "公开公告")
            self.assertEqual(government["label"], "L1 公开")

    def test_learning_updates_only_the_selected_adapter(self):
        with tempfile.TemporaryDirectory() as temp:
            learner = NeuralKnowledgeLearner(Path(temp), fake_encoder)
            learner.learn("知识库A", "公开说明", "L1 公开")
            before = learner.domain_status("知识库A")["updates"]
            learner.learn("知识库B", "内部指标", "L2 内部")
            after = learner.domain_status("知识库A")["updates"]
            self.assertEqual(before, after)
            self.assertEqual(
                learner.domain_status("知识库B")["samples_seen"],
                1,
            )

    def test_adapt_domain_encodes_only_unseen_samples(self):
        encoded = []

        def counting_encoder(texts):
            encoded.extend(texts)
            return fake_encoder(texts)

        with tempfile.TemporaryDirectory() as temp:
            learner = NeuralKnowledgeLearner(
                Path(temp),
                counting_encoder,
                encoder_id="test-encoder",
            )
            samples = [
                ("公开公告", "L1 公开"),
                ("公开接口文档", "L1 公开"),
                ("内部预算", "L2 内部"),
                ("内部经营指标", "L2 内部"),
            ]
            learner.fit_domain("知识库A", samples)
            self.assertEqual(len(encoded), 4)

            status = learner.adapt_domain("知识库A", samples)
            self.assertEqual(len(encoded), 4)
            self.assertEqual(status["last_encoded"], 0)
            self.assertEqual(status["last_skipped"], 4)

            status = learner.adapt_domain(
                "知识库A",
                samples + [("内部成本分析", "L2 内部")],
            )
            self.assertEqual(len(encoded), 5)
            self.assertEqual(status["last_encoded"], 1)
            self.assertEqual(status["last_skipped"], 4)


if __name__ == "__main__":
    unittest.main()
