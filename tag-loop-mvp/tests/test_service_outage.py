"""Saving an audit decision survives optional service outages."""

from io import BytesIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from tests.http_client import APIClient
from src.app import TagStore, create_app
from tests.test_app import FakeJevEngine, FakeNeuralLearner, FakeRAGService, rag_encoder
from src.retrieval import RAGKnowledgeService
from tools.policy_pilot_smoke import wait_for_task


class OfflineNeural(FakeNeuralLearner):
    def status(self):
        raise ConnectionError("模型连接已断开")

    def learn(self, *args):
        raise AssertionError("验收中禁止训练")


class UnavailableStatusRag(FakeRAGService):
    def status(self):
        raise ConnectionError("索引服务不可用")


class ServiceOutageTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.store = TagStore(root / "audit.sqlite3", root / "model.joblib")
        self.neural = OfflineNeural()
        self.rag = FakeRAGService()

    def client(self, rag=None):
        with patch.dict(os.environ, {"TAGLOOP_BGE_URL": "", "TAGLOOP_PILOT": "0"}):
            return APIClient(create_app(
                self.store, jev_engine=FakeJevEngine(), neural_learner=self.neural,
                rag_service=rag or self.rag,
            ))

    def new_record(self):
        return self.store.add_analyzed_document(
            "CRM 手工记录", "仅供本部门核对的订单统计",
            {"label": "L2 内部", "confidence": 0.92}, knowledge_base="CRM",
        )["record_id"]

    def test_state_survives_model_and_search_status_failures(self):
        client = self.client(UnavailableStatusRag())
        response = client.get("/api/state")
        self.assertEqual(response.status_code, 200, response.content)
        self.assertFalse(response.json()["engines"]["neural"]["available"])
        self.assertFalse(response.json()["engines"]["neural"]["running"])
        self.assertTrue(response.json()["engines"]["neural"]["error"])
        self.assertFalse(response.json()["engines"]["rag"]["available"])
        self.assertEqual(client.get("/health").status_code, 200)

    def test_jev_outage_is_reported_without_losing_health_endpoint(self):
        with patch.dict(os.environ, {"TAGLOOP_BGE_URL": "", "TAGLOOP_PILOT": "0"}):
            jev = FakeJevEngine()
            client = APIClient(create_app(
                self.store, jev_engine=jev, neural_learner=FakeNeuralLearner(), rag_service=self.rag,
            ))
        with patch.object(jev, "status", side_effect=ConnectionError("本地判断离线")):
            response = client.get("/api/state")
            self.assertEqual(response.status_code, 200)
            self.assertFalse(response.json()["engines"]["jev"]["running"])
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertFalse(health.json()["jev_running"])

    def test_running_bge_service_is_reported_offline_after_connection_loss(self):
        offline = False
        status_timeouts = []

        class ToggleBge:
            def __init__(self, url, timeout=120.0):
                self.timeout = timeout

            def health(self):
                return {"running": True, "base_model": "BGE", "embedding_dim": 768}

            def status(self):
                status_timeouts.append(self.timeout)
                if offline:
                    raise ConnectionError("BGE 离线")
                return {"available": True, "running": True, "domains": []}

            def embed_texts(self, texts):
                return rag_encoder(texts)

        with patch.dict(os.environ, {
            "TAGLOOP_BGE_URL": "http://127.0.0.1:4182", "TAGLOOP_PILOT": "0",
        }), patch("src.app.HTTPBGEAdapter", ToggleBge):
            client = APIClient(create_app(
                self.store, jev_engine=FakeJevEngine(), rag_service=self.rag,
            ))
        self.assertTrue(client.get("/api/state").json()["engines"]["bge"]["running"])
        offline = True
        response = client.get("/api/state")
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["engines"]["bge"]["running"])
        self.assertFalse(response.json()["engines"]["neural"]["available"])
        self.assertEqual(set(status_timeouts), {3.0})

    def test_individual_review_returns_saved_result_and_finishes_index_job(self):
        client = self.client()
        record_id = self.new_record()
        with patch.object(self.neural, "learn", return_value={"available": False, "skipped": True}) as learn:
            response = client.post(f"/api/records/{record_id}/review", json={
                "label": "L2 内部", "reviewer": "验收审核员",
            })
            self.assertEqual(response.status_code, 200, response.content)
            self.assertTrue(self.store.get_record(record_id)["reviewed"])
            task = response.json()["result"]["task"]
            self.assertTrue(wait_for_task(client, task)["rag_indexed"])
            learn.assert_not_called()
        with self.store.database() as connection:
            self.assertEqual(connection.execute(
                "SELECT indexed FROM review_updates WHERE record_id=?", (record_id,),
            ).fetchone()["indexed"], 1)

    def test_backend_can_connect_to_bge_after_starting_without_it(self):
        bge_health = {"running": True, "base_model": "BGE", "embedding_dim": 768}
        with patch.dict(os.environ, {"TAGLOOP_BGE_URL": "http://127.0.0.1:4182", "TAGLOOP_PILOT": "0"}), \
                patch("src.app.HTTPBGEAdapter.health", return_value=None) as health, \
                patch("src.app.HTTPBGEAdapter.status", return_value={"running": True, "available": True, "domains": []}):
            client = APIClient(create_app(self.store, jev_engine=FakeJevEngine(), rag_service=self.rag))
            self.assertFalse(client.get("/api/state").json()["engines"]["bge"]["running"])
            self.assertEqual(client.post("/api/engine/connect-bge").status_code, 503)
            health.return_value = bge_health
            self.assertEqual(client.post("/api/engine/connect-bge").status_code, 200)
            engines = client.get("/api/state").json()["engines"]
            self.assertTrue(engines["bge"]["running"])
            self.assertTrue(engines["neural"]["running"])

    def test_bulk_review_survives_optional_model_outage(self):
        rag = RAGKnowledgeService(self.store.db_path, rag_encoder)
        rag.add_document(
            title="分级制度", content="官网客服电话为公开信息。", knowledge_base="CRM", version="v1",
        )
        client = self.client(rag)
        rules = (
            "category,sharing,label,policy_title,policy_version,clause,protection\n"
            "客服电话,对外,L1 公开,分级制度,v1,官网客服电话为公开信息。,核对公开渠道\n"
        )
        self.assertEqual(client.post("/api/governance/rules", data={
            "knowledge_base": "CRM", "version": "rules-v1",
            "file": (BytesIO(rules.encode()), "rules.csv"),
        }).status_code, 201)
        inventory = (
            "external_id,text,source,asset_path,category,purpose,owner,sharing,revision,scan_category,inventory_round\n"
            "CRM-001,官网客服热线,CRM,crm.hotline,客服电话,官网联系,客服部,对外,r1,客服电话,第一期\n"
        )
        submitted = client.post("/api/batches", data={
            "knowledge_base": "CRM", "file": (BytesIO(inventory.encode()), "inventory.csv"),
        })
        self.assertEqual(submitted.status_code, 202, submitted.content)
        wait_for_task(client, submitted.json()["task"])
        batch = submitted.json()["batch_id"]
        record = client.get(f"/api/records?batch_id={batch}&status=bulk").json()["items"][0]
        with patch.object(self.neural, "learn", return_value={"available": False, "skipped": True}):
            reviewed = client.post(f"/api/batches/{batch}/bulk-review", json={
                "items": [{"id": record["id"], "token": record["bulk_review_token"]}],
                "reviewer": "验收审核员",
            })
            self.assertEqual(reviewed.status_code, 200, reviewed.content)
            self.assertFalse(reviewed.json()["skipped"])
            self.assertTrue(wait_for_task(client, reviewed.json()["accepted"][0]["task"])["rag_indexed"])
        export = client.get(f"/api/batches/{batch}/export.csv")
        self.assertEqual(export.status_code, 200)
        self.assertIn("L1 公开", export.content.decode("utf-8-sig"))

    def test_failed_index_can_resume_without_training(self):
        client = self.client()
        record_id = self.new_record()
        payload = {"label": "L2 内部", "reviewer": "验收审核员"}
        with patch.object(self.neural, "learn", return_value={"available": False, "skipped": True}) as learn:
            with patch.object(self.rag, "index_case", side_effect=ConnectionError("暂时无法更新")):
                response = client.post(f"/api/records/{record_id}/review", json=payload)
                self.assertEqual(response.status_code, 200, response.content)
                task_id = response.json()["result"]["task"]["id"]
                for _ in range(200):
                    task = client.get(f"/api/tasks/{task_id}").json()["task"]
                    if task["status"] in {"completed", "failed"}:
                        break
                    time.sleep(0.01)
                self.assertEqual(task["status"], "failed", task)
            retried = client.post(f"/api/records/{record_id}/review", json=payload)
            self.assertEqual(retried.status_code, 200, retried.content)
            self.assertTrue(wait_for_task(client, retried.json()["result"]["task"])["rag_indexed"])
            learn.assert_not_called()


if __name__ == "__main__":
    unittest.main()
