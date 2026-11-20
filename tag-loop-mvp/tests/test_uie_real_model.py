from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import unittest

import numpy as np

from src.entity_extractor import UIEEntityExtractor


class RealUIESmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.extractor = UIEEntityExtractor()
        if not cls.extractor.available():
            raise unittest.SkipTest("UIE model files are not installed")

    def test_real_model_survives_different_caller_threads(self):
        texts = [
            (
                "患者张三联系电话13800138000，身份证号110101199003071234，"
                "现住杭州市西湖区文三路88号，诊断为高血压。"
            ),
            (
                "客户李四手机号13900001111，邮箱lisi@example.com，"
                "身份证号320101198001011234。"
            ),
        ]

        with ThreadPoolExecutor(max_workers=2) as callers:
            results = list(callers.map(self.extractor.extract, texts))

        for result in results:
            self.assertEqual(result["engine"], "uie-tiny", result["error"])
            self.assertEqual(result["model"], "uie-tiny")
            self.assertIsNone(result["error"])
            self.assertTrue(result["entities"])
            self.assertTrue(
                all(item["source"] == "uie-tiny" for item in result["entities"])
            )

        first_entities = {
            item["label"]: item for item in results[0]["entities"]
        }
        identity = first_entities.get("身份证号")
        self.assertIsNotNone(identity)
        self.assertEqual(identity["suggested_label"], "L4 核心")
        self.assertNotIn("110101199003071234", identity["value"])
        self.assertTrue(identity["value"].startswith("110"))

        status = self.extractor.status()
        self.assertTrue(status["running"])
        self.assertIsNone(status["error"])

    def test_frozen_ernie_encoder_outputs_normalized_vectors(self):
        vectors = self.extractor.embed_texts(
            [
                "内部经营指标只允许管理层查看",
                "公开接口文档不包含个人信息",
            ]
        )
        self.assertEqual(vectors.shape, (2, 768))
        norms = np.linalg.norm(vectors, axis=1)
        np.testing.assert_allclose(norms, np.ones(2), rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
