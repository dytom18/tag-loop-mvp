import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from fastapi.testclient import TestClient

from src.app import TagStore, create_app
from src.bge_adapter import HTTPBGEAdapter
from src.services import bge_service
from tests.test_app import FakeJevEngine, FakeNeuralLearner, FakeRAGService


PATH = "/api/experiments/enterprise-heads"


class RecruitmentFeatureTests(unittest.TestCase):
    def test_candidate_contact_is_distinguished_from_an_empty_or_public_phone(self):
        features = bge_service.recruitment_contact_features
        self.assertEqual(features("应聘产品经理的作业评语与申请人私人电话仅招聘组可见。")[0], 1)
        self.assertEqual(features("应聘表删除了姓名，但保留候选人手机号和评语。")[0], 1)
        self.assertEqual(features("内部面试用空模板有候选人电话号码栏，未填写。")[:2], (0, 1))
        self.assertEqual(features("公司对外公示的招聘咨询电话是企业总机。")[:3], (0, 0, 1))
        self.assertEqual(features("候选人电话号码是否填写尚未核实。")[0], 0)
        self.assertEqual(features("财务报告有联系人电话号码。"), (0, 0, 0, 0))


class EnterpriseBundleSelectionTests(unittest.TestCase):
    def test_model_service_prefers_latest_completed_revision_with_fallbacks(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        original = root / "bundle"
        candidate = root / "bundle-crm-v2"
        candidate.mkdir()
        newest = root / "bundle-hr-fin-v2"
        newest.mkdir()
        targeted = root / "bundle-hr-recruitment-v4"
        targeted.mkdir()
        with (
            patch.object(bge_service, "EXPERIMENT_BUNDLE", original),
            patch.object(bge_service, "BGEAdapterService"),
            patch.object(bge_service, "EnterpriseHeadExperiment") as experiment,
        ):
            bge_service.create_app()
            experiment.assert_called_once_with(original)
            experiment.reset_mock()
            (candidate / "manifest.json").write_text("{}", encoding="utf-8")
            bge_service.create_app()
            experiment.assert_called_once_with(candidate)
            experiment.reset_mock()
            (newest / "manifest.json").write_text("{}", encoding="utf-8")
            bge_service.create_app()
            experiment.assert_called_once_with(newest)
            experiment.reset_mock()
            (targeted / "manifest.json").write_text("{}", encoding="utf-8")
            bge_service.create_app()
            experiment.assert_called_once_with(targeted)


class EnterpriseExperimentTests(unittest.TestCase):
    def create_client(self, pilot=False):
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.store = TagStore(directory / "experiment.sqlite3", directory / "unused.joblib")
        with patch.dict(os.environ, {"TAGLOOP_PILOT": "1" if pilot else "0",
                                     "TAGLOOP_BGE_URL": "http://127.0.0.1:4182"}), \
                patch.object(HTTPBGEAdapter, "health", return_value=None):
            return self.enterContext(TestClient(create_app(
                self.store, jev_engine=FakeJevEngine(),
                neural_learner=FakeNeuralLearner(), rag_service=FakeRAGService(),
            )))

    def test_development_trial_returns_both_outputs_without_writing_a_record(self):
        client = self.create_client()
        result = {"business_category": {"label": "账户与身份"}, "sensitivity": {"label": "L3"},
                  "profile": "crm", "review_required": True}
        with patch.object(HTTPBGEAdapter, "_request", return_value={"result": result}) as service:
            response = client.post(PATH, json={"profile": "crm", "text": "  客户邮箱用于身份核验  "})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["result"], result)
        service.assert_called_once_with("/experiments/enterprise-heads/predict",
                                        {"profile": "crm", "text": "客户邮箱用于身份核验"})
        with self.store.database() as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM records").fetchone()[0], 0)
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM review_events").fetchone()[0], 0)

    def test_pilot_disables_status_and_inference(self):
        client = self.create_client(pilot=True)
        with patch.object(HTTPBGEAdapter, "_request") as service:
            self.assertEqual(client.get(PATH).status_code, 403)
            self.assertEqual(client.post(PATH, json={"profile": "crm", "text": "客户邮箱"}).status_code, 403)
        service.assert_not_called()

    def test_bad_input_does_not_contact_the_model_service(self):
        client = self.create_client()
        with patch.object(HTTPBGEAdapter, "_request") as service:
            for payload in ([], {"text": "资产", "profile": "unknown"}, {"profile": "crm", "text": " "},
                            {"profile": "crm", "text": "字" * 4001}):
                with self.subTest(payload=type(payload).__name__):
                    self.assertEqual(client.post(PATH, json=payload).status_code, 400)
        service.assert_not_called()

    def test_unavailable_models_have_an_actionable_message(self):
        client = self.create_client()
        service_error = HTTPError("http://127.0.0.1", 404, "Not Found", {}, None)
        with patch.object(HTTPBGEAdapter, "_request", side_effect=service_error):
            self.assertFalse(client.get(PATH).json()["available"])
            response = client.post(PATH, json={"profile": "crm", "text": "客户邮箱"})
        self.assertEqual(response.status_code, 503)
        self.assertIn("BGE", response.json()["error"])
