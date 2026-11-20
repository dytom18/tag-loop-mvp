from __future__ import annotations

import unittest

from src.services.bge_service import (
    BASE_MODEL,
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


if __name__ == "__main__":
    unittest.main()
