from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.http_client import APIClient
from src.app import TagStore, create_app
from src.reason_client import ReasonLearningError
from tests.test_app import FakeJevEngine, FakeNeuralLearner, FakeRAGService


class RecordingReasonLearner:
    def __init__(self):
        self.trained = {}
        self.generated = []
        self.failure = None
        self.train_failure = None
        self.reset_failure = None

    def status(self, domain):
        samples = self.trained.get(domain, [])
        return {
            "knowledge_base": domain,
            "status": "trained" if samples else "not_trained",
            "sample_count": len(samples),
            "min_samples": 3,
            "base_model_available": True,
        }

    def train(self, domain, samples):
        if self.train_failure:
            raise self.train_failure
        self.trained[domain] = samples
        return self.status(domain)

    def generate(self, domain, evidence):
        if self.failure:
            raise self.failure
        self.generated.append((domain, evidence))
        return "已确认访问范围，应按内部信息管理。"

    def reset(self):
        if self.reset_failure:
            raise self.reset_failure
        self.trained.clear()


class ReasonIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        root = Path(self.temp_dir.name)
        self.store = TagStore(root / "test.sqlite3", root / "model.joblib")
        self.kb = "技术支持"

    def client(self, **kwargs):
        with patch.dict(os.environ, {"TAGLOOP_BGE_URL": ""}):
            return APIClient(create_app(
                self.store,
                jev_engine=FakeJevEngine(),
                neural_learner=FakeNeuralLearner(),
                rag_service=FakeRAGService(),
                **kwargs,
            ))

    def record(self, text, *, knowledge_base=None, note=None, reviewer="审核员", label=None):
        record = self.store.add_analyzed_document(
            text,
            text,
            {
                "label": "L1 公开",
                "confidence": 0.91,
                "fusion": {
                    "review_reasons": ["模型判断线索"],
                    "rag": {
                        "items": [
                            {"kind": "policy", "text": "内部制度约定", "metadata": {"title": "制度"}},
                            {"kind": "case", "text": "历史案例私有文字"},
                        ],
                    },
                },
            },
            knowledge_base=knowledge_base or self.kb,
        )
        record_id = record["record_id"]
        if note is not None:
            self.store.review_record(
                record_id, label or ("L2 内部" if note else "L1 公开"), note=note, reviewer=reviewer,
            )
        return record_id

    def train_and_wait(self, client, expected_status="completed"):
        response = client.post("/api/tasks/train-reason-model", json={"knowledge_base": self.kb})
        self.assertEqual(response.status_code, 202, response.json())
        task_id = response.json()["task"]["id"]
        for _ in range(200):
            task = client.get(f"/api/tasks/{task_id}").json()["task"]
            if task["status"] not in {"queued", "running"}:
                break
            time.sleep(0.01)
        self.assertEqual(task["status"], expected_status, task)
        return task

    def test_status_counts_only_explicit_reasons_in_same_knowledge_base(self):
        client = self.client()
        self.record("同库已审核", note="这是人工理由甲。")
        self.record("其他库已审核", knowledge_base="其他库", note="这是另一个库的理由。")
        self.record("同库未审核")
        self.record("同库无理由", note="")
        self.record("单篇已审核", note="单篇审核不要求填写姓名。", reviewer="")
        missing_batch_reviewer = self.record("批次未填写审核人", note="这条记录缺少批次审核人。", reviewer="")
        inherited_id = self.record("沿用上期", note="沿用上期已有说明。")
        with self.store.database() as connection:
            connection.execute("UPDATE records SET review_action = 'inherited' WHERE id = ?", (inherited_id,))
            connection.execute("UPDATE records SET batch_id = 'example-batch' WHERE id = ?", (missing_batch_reviewer,))

        response = client.get("/api/reason-model/status", query_string={"knowledge_base": self.kb})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["training_samples"], 2)
        self.assertEqual(response.json()["model"]["status"], "unavailable")
        self.assertNotIn("这是人工理由甲", response.text)

    def test_background_job_trains_on_human_reason_target_and_approved_label(self):
        learner = RecordingReasonLearner()
        client = self.client(reason_learner=learner)
        self.record("排班说明", note="较早的人工理由。")
        self.record("排班说明", note="较新的人工理由。")
        self.record("项目资料", note="仅供团队使用。")
        self.record("绩效规则摘要", note="仅限相关人员。")
        self.record("不同团队", knowledge_base="其他库", note="另一个库的理由。")

        result = self.train_and_wait(client)["result"]
        self.assertEqual(result["training_samples"], 3)
        self.assertEqual(result["model"]["status"], "trained")
        examples = learner.trained[self.kb]
        self.assertEqual({sample["text"]: sample["reason"] for sample in examples}, {
            "排班说明": "较新的人工理由。",
            "项目资料": "仅供团队使用。",
            "绩效规则摘要": "仅限相关人员。",
        })
        self.assertEqual({sample["label"] for sample in examples}, {"L2 内部"})
        self.assertIn("内部制度约定", json.dumps(examples, ensure_ascii=False))
        self.assertNotIn("历史案例私有文字", json.dumps(examples, ensure_ascii=False))
        self.assertNotIn("较新的人工理由", json.dumps(result, ensure_ascii=False))

    def test_same_description_with_different_purposes_remains_distinct(self):
        learner = RecordingReasonLearner()
        client = self.client(reason_learner=learner)
        purposes = ("服务回访", "账号核验", "工作排班")
        records = [(self.record("业务系统描述", note=f"这个理由对应{purpose}。"), purpose) for purpose in purposes]
        with self.store.database() as connection:
            connection.executemany(
                "UPDATE records SET asset_context_json = ? WHERE id = ?",
                [(json.dumps({"purpose": purpose}, ensure_ascii=False), record_id) for record_id, purpose in records],
            )

        self.train_and_wait(client)
        self.assertEqual({row["purpose"] for row in learner.trained[self.kb]}, {"服务回访", "账号核验", "工作排班"})

    def test_failed_background_training_preserves_reviews(self):
        learner = RecordingReasonLearner()
        learner.train_failure = ReasonLearningError("底座不可用", "base_model_missing")
        client = self.client(reason_learner=learner)
        ids = [self.record(f"团队资料 {index}", note="确认内部权限。") for index in range(3)]
        previous = [self.store.get_record(record_id) for record_id in ids]

        task = self.train_and_wait(client, "failed")
        self.assertEqual(task["error"], "底座不可用")
        self.assertEqual([self.store.get_record(record_id) for record_id in ids], previous)

    def test_generation_uses_stored_label_and_returns_a_separate_advice(self):
        learner = RecordingReasonLearner()
        client = self.client(reason_learner=learner)
        record_id = self.record("值班联系人岗位", note="人工只允许内部查看。")
        previous = self.store.get_record(record_id)

        response = client.post(f"/api/records/{record_id}/suggest-reason", json={"label": "L4 核心"})
        self.assertEqual(response.status_code, 200, response.json())
        self.assertEqual(response.json()["label"], "L2 内部")
        self.assertEqual(response.json()["suggestion"]["source"], "learned_reason_model")
        self.assertEqual(response.json()["suggestion"]["reason"], "已确认访问范围，应按内部信息管理。")
        domain, evidence = learner.generated[-1]
        self.assertEqual((domain, evidence["text"], evidence["label"]), (self.kb, "值班联系人岗位", "L2 内部"))
        self.assertNotIn("人工只允许内部查看", json.dumps(evidence, ensure_ascii=False))
        self.assertEqual(self.store.get_record(record_id), previous)

    def test_generation_failure_leaves_review_record_intact(self):
        learner = RecordingReasonLearner()
        learner.failure = RuntimeError("模型运行失败")
        client = self.client(reason_learner=learner)
        record_id = self.record("内部计费摘要")
        previous = self.store.get_record(record_id)

        with self.assertLogs(level="ERROR"):
            response = client.post(f"/api/records/{record_id}/suggest-reason")
        self.assertEqual(response.status_code, 503, response.json())
        self.assertEqual(self.store.get_record(record_id), previous)

    def test_untrained_model_returns_actionable_status(self):
        learner = RecordingReasonLearner()
        learner.failure = ReasonLearningError("请先训练本库理由模型", "not_trained")
        client = self.client(reason_learner=learner)
        record_id = self.record("内部会议通知")

        response = client.post(f"/api/records/{record_id}/suggest-reason")
        self.assertEqual(response.status_code, 409, response.json())
        self.assertEqual(response.json()["code"], "not_trained")

    def test_replacing_existing_workspace_also_clears_reason_model(self):
        learner = RecordingReasonLearner()
        learner.trained[self.kb] = [{"reason": "已有的理由训练数据"}]
        client = self.client(reason_learner=learner)
        self.record("已有工作区记录")

        response = client.post("/api/demo/long-text", json={"confirmation": "RESET"})
        self.assertEqual(response.status_code, 200, response.json())
        self.assertEqual(learner.status(self.kb)["status"], "not_trained")

    def test_reset_preserves_usability_without_reusing_old_reason_models(self):
        learner = RecordingReasonLearner()
        learner.trained[self.kb] = [{"reason": "已有的理由训练数据"}]
        learner.reset_failure = ReasonLearningError("无法清空理由模型")
        client = self.client(reason_learner=learner)
        record_id = self.record("应清空的记录")

        response = client.post("/api/reset", json={"confirmation": "RESET"})
        self.assertEqual(response.status_code, 200, response.json())
        self.assertTrue(response.json()["reason_models_reset_pending"])
        self.assertEqual(client.get(f"/api/records/{record_id}").status_code, 404)
        status_url = "/api/reason-model/status"
        pending = client.get(status_url, query_string={"knowledge_base": self.kb}).json()["model"]
        self.assertFalse(pending["ready"])
        self.assertEqual(pending["sample_count"], 0)
        new_id = self.record("新工作区记录")
        self.assertEqual(client.post(f"/api/records/{new_id}/suggest-reason").status_code, 409)
        self.assertEqual(learner.generated, [])

        learner.reset_failure = None
        for index in range(3):
            self.record(f"新工作区审核 {index}", note="仅限内部查看。")
        self.train_and_wait(client)
        self.assertEqual(len(learner.trained[self.kb]), 3)
        self.assertEqual(client.post(f"/api/records/{new_id}/suggest-reason").status_code, 200)
