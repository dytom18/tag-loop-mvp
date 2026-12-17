import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tests.http_client import APIClient
from src.app import TagStore, create_app
from tests.test_app import FakeJevEngine


class RuleDetectionTests(unittest.TestCase):
    def test_removed_entity_endpoints_and_model_status(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store = TagStore(root / "test.sqlite3", root / "model.joblib")
            with patch.dict(os.environ, {"TAGLOOP_BGE_URL": "", "TAGLOOP_PILOT": "0"}):
                client = APIClient(create_app(store, jev_engine=FakeJevEngine()))
            self.assertEqual(client.get("/api/entities/status").status_code, 404)
            self.assertEqual(client.post("/api/entities/extract", json={"text": "测试"}).status_code, 404)
            self.assertEqual(client.post("/api/records/1/entities").status_code, 404)
            self.assertFalse(any("/entities" in route.path for route in client.app.routes))
            self.assertNotIn("uie", client.get("/api/state").json()["engines"])

    def test_missing_bge_uses_keyword_search_and_rules(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store = TagStore(root / "test.sqlite3", root / "model.joblib")
            with patch.dict(os.environ, {"TAGLOOP_BGE_URL": "", "TAGLOOP_PILOT": "0"}):
                client = APIClient(create_app(store, jev_engine=FakeJevEngine()))
            state = client.get("/api/state").json()
            self.assertEqual(state["engines"]["rag"]["encoder_id"], "keyword-only")
            result = client.post("/api/documents/analyze", json={
                "text": "合同联系人手机号13800138000", "engine": "jev",
            })
            self.assertEqual(result.status_code, 200)
            prediction = result.json()["result"]["prediction"]
            self.assertNotIn("uie", prediction)
            self.assertNotIn("uie_entities", prediction)
            self.assertIn("手机号", {item["label"] for item in prediction["entities"]})
            self.assertTrue(any(item["name"] == "联系方式" for item in prediction["evidence"]))

    def test_unavailable_bge_falls_back_to_search_in_the_selected_library(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store = TagStore(root / "test.sqlite3", root / "model.joblib")
            with patch.dict(os.environ, {"TAGLOOP_BGE_URL": "http://127.0.0.1:1", "TAGLOOP_PILOT": "0"}), patch(
                "src.app.HTTPBGEAdapter.health", return_value=None,
            ):
                client = APIClient(create_app(store, jev_engine=FakeJevEngine()))
            for kb in ("企业甲", "企业乙"):
                response = client.post("/api/knowledge/documents", json={
                    "knowledge_base": kb, "title": kb + "制度", "version": "v1",
                    "content": "手机号按 L3 敏感管理。",
                })
                self.assertEqual(response.status_code, 200)
            response = client.post("/api/suggest", json={
                "knowledge_base": "企业甲", "text": "手机号13800138000", "engine": "jev",
            })
            self.assertEqual(response.status_code, 200)
            rag = response.json()["result"]["prediction"]["rag"]
            self.assertEqual(rag["knowledge_base"], "企业甲")
            self.assertGreater(rag["policy_count"], 0)
            self.assertTrue(all(item["metadata"]["title"] == "企业甲制度" for item in rag["items"]))

    def test_format_rules_preserve_scanning_without_identifier_false_positives(self):
        from src.sensitive_rules import extract_rule_entities, scan_sample_categories

        self.assertEqual(scan_sample_categories("customer-demo@example.invalid"), ["电子邮箱"])
        self.assertEqual(scan_sample_categories("400-800-1234"), ["公开客服热线"])
        self.assertEqual(extract_rule_entities("记录 MANUAL-00007，候选人简历包含手机号"), [])
        entities = extract_rule_entities("身份证号110101199003071234，手机号13800138000")
        self.assertEqual({item["label"] for item in entities}, {"身份证号", "银行卡号", "手机号"})
        self.assertTrue(all(item["source"] == "rule" for item in entities))


if __name__ == "__main__":
    unittest.main()
