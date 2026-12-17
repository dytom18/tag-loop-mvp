import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tests.http_client import APIClient
from src.app import TagStore, create_app
from src.online_learning import OnlineTextLearner
from src.retrieval import RAGKnowledgeService
from tests.test_app import FakeJevEngine, FakeNeuralLearner, FakeRAGService
from tools.policy_pilot_smoke import wait_for_task


class PilotModeTests(unittest.TestCase):
    def test_keyword_only_pilot_can_index_and_find_policy_without_model_install(self):
        with TemporaryDirectory() as folder:
            rag = RAGKnowledgeService(Path(folder) / "crm.sqlite3", encoder=None, encoder_id="keyword-only")
            rag.add_document(
                title="分级制度", content="客户个人电子邮箱按 L3 敏感管理。", knowledge_base="CRM",
            )
            items = rag.search("电子邮箱", "CRM", kinds=["policy"])
            self.assertEqual(items[0]["metadata"]["title"], "分级制度")
            self.assertTrue(items[0]["bm25_rank"])
            self.assertFalse(items[0].get("vector_rank"))
            self.assertEqual(rag.search("电子邮箱", "其他库"), [])

    def test_local_pilot_reviews_update_search_without_training(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store = TagStore(root / "tagloop.sqlite3", root / "model.joblib")
            online = OnlineTextLearner(root / "online_model.joblib")
            learner = FakeNeuralLearner()
            with patch.dict(os.environ, {"TAGLOOP_PILOT": "1", "TAGLOOP_BGE_URL": ""}):
                client = APIClient(create_app(
                    store, jev_engine=FakeJevEngine(),
                    neural_learner=learner, rag_service=FakeRAGService(),
                ))
            self.assertTrue(client.get("/api/state").json()["pilot_mode"])
            self.assertEqual(client.post("/api/tasks/train-adapter", json={}).status_code, 403)
            self.assertEqual(client.post("/api/tasks/train-reason-model", json={}).status_code, 403)
            suggestion = client.post("/api/documents/analyze", json={"text": "门店运营统计", "engine": "fusion"})
            self.assertEqual(suggestion.status_code, 200, suggestion.json())
            record_id = suggestion.json()["result"]["record"]["record_id"]
            saved = client.post(f"/api/records/{record_id}/review", json={
                "label": "L2 内部", "note": "仅供运营部内部使用", "reviewer": "测试审核员",
            })
            self.assertEqual(saved.status_code, 200, saved.json())
            indexed = wait_for_task(client, saved.json()["result"]["task"])
            self.assertTrue(indexed["rag_indexed"])
            self.assertTrue(indexed["online_learning"]["skipped"])
            self.assertFalse(online.ready())
            self.assertFalse(store.model_path.exists())
            self.assertFalse(online.model_path.exists())

