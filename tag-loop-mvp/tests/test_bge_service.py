from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
import unittest
from unittest.mock import Mock, patch

from src.services.bge_service import (
    AdaptRequest,
    BASE_MODEL,
    BGEAdapterService,
    EMBEDDING_DIMENSION,
    metadata_is_compatible,
)


class BgeServiceTests(unittest.TestCase):
    def test_unified_embedding_dimension(self):
        self.assertEqual(EMBEDDING_DIMENSION, 768)
        self.assertTrue(BASE_MODEL.endswith("bge-base-zh-v1.5"))

    def test_rejects_legacy_512_dimension_adapter(self):
        legacy = {
            "base_model": "BAAI/bge-small-zh-v1.5",
            "embedding_dim": 512,
        }
        current = {
            "base_model": BASE_MODEL,
            "embedding_dim": 768,
        }
        self.assertFalse(metadata_is_compatible(legacy))
        self.assertTrue(metadata_is_compatible(current))


class BgeAdaptationSamplesTests(unittest.TestCase):
    def setUp(self):
        self.directory = self.enterContext(TemporaryDirectory())
        self.domain = {
            "root": Path(self.directory),
            "metadata": {"head_updates": 1},
            "model": object(),
            "head": object(),
            "samples": [
                {"text": "公开客服电话", "label": "L1"},
                {"text": "客户邮箱用于身份核验", "label": "L2"},
            ],
        }
        self.service = BGEAdapterService.__new__(BGEAdapterService)
        self.service.lock = RLock()
        self.service._load_domain = Mock(return_value=self.domain)
        self.service._encode = Mock(return_value=object())
        self.service._fit_head = Mock(return_value=object())
        self.dump = self.enterContext(patch("joblib.dump"))

    def adapt(self, *samples):
        return self.service.adapt(AdaptRequest(
            domain="CRM", samples=[{"text": text, "label": label} for text, label in samples],
        ))

    def assert_training_samples(self, expected):
        self.service._encode.assert_called_once()
        self.service._fit_head.assert_called_once()
        texts = self.service._encode.call_args.args[1]
        labels = self.service._fit_head.call_args.args[1]
        self.assertCountEqual(list(zip(texts, labels)), expected)
        saved = json.loads((self.domain["root"] / "samples.json").read_text(encoding="utf-8"))
        self.assertCountEqual([(item["text"], item["label"]) for item in saved], expected)

    def test_correction_replaces_the_old_grade_and_repeat_is_a_noop(self):
        result = self.adapt((" 客户邮箱用于身份核验 ", "L3"))
        self.assert_training_samples([("公开客服电话", "L1"), ("客户邮箱用于身份核验", "L3")])
        self.assertEqual(result["classes"], ["L1", "L3"])

        result = self.adapt(("客户邮箱用于身份核验", "L3"))
        self.assertEqual(result["head_encoded"], 0)
        self.service._fit_head.assert_called_once()
        self.dump.assert_called_once()

    def test_existing_conflict_is_cleaned_when_current_grade_is_already_present(self):
        self.domain["samples"].append({"text": "客户邮箱用于身份核验", "label": "L3"})
        self.adapt(("客户邮箱用于身份核验", "L3"))
        self.assert_training_samples([("公开客服电话", "L1"), ("客户邮箱用于身份核验", "L3")])

    def test_old_conflict_without_a_current_grade_is_excluded(self):
        self.domain["samples"].append({"text": "客户邮箱用于身份核验", "label": "L3"})
        self.adapt(("内部订单汇总", "L2"))
        self.assert_training_samples([("公开客服电话", "L1"), ("内部订单汇总", "L2")])

    def test_correction_leaving_one_grade_stops_before_any_model_update(self):
        with self.assertRaisesRegex(ValueError, "两个不同级别"):
            self.adapt(("客户邮箱用于身份核验", "L1"))
        self.service._encode.assert_not_called()
        self.service._fit_head.assert_not_called()
        self.dump.assert_not_called()


if __name__ == "__main__":
    unittest.main()
