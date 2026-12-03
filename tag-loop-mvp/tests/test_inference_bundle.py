from __future__ import annotations

import json
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.services.inference_service import (
    BASE_MODEL,
    EMBEDDING_DIMENSION,
    BundleError,
    create_app,
    load_bundle,
    validate_bundle,
)
from tools.package_setfit import build_bundle


LABELS = ["L1 公开", "L2 内部"]
TOKEN = "local-test-authentication-token"
VERSIONS = {
    "fastapi": "0.163.1",
    "huggingface-hub": "1.33.0",
    "joblib": "1.6.0",
    "numpy": "2.5.4",
    "pydantic": "2.14.3",
    "safetensors": "0.8.0",
    "scikit-learn": "1.9.1",
    "scipy": "1.18.1",
    "sentence-transformers": "5.7.0",
    "tokenizers": "0.23.3",
    "torch": "2.11.0+cu128",
    "transformers": "5.23.0",
    "uvicorn": "0.54.0",
}


class ReadyModel:
    manifest = {"version": "1.2.3-pilot.1", "rule_version": "CRM-v1"}

    def predict(self, text: str) -> dict:
        return {"label": LABELS[0], "confidence": 0.7, "abstain": False}


class InferenceBundleTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "source"
        self.target = self.root / "bundle"
        encoder = self.source / "encoder"
        (encoder / "1_Pooling").mkdir(parents=True)
        (self.source / "metadata.json").write_text(json.dumps({
            "domain": "private demo domain",
            "base_model": BASE_MODEL,
            "embedding_dim": EMBEDDING_DIMENSION,
            "classes": LABELS,
        }), encoding="utf-8")
        (self.source / "samples.json").write_text("PRIVATE TRAINING SAMPLE", encoding="utf-8")
        (self.source / "head.joblib").write_bytes(b"fixture head")
        (encoder / "model.safetensors").write_bytes(b"fixture weights")
        (encoder / "config.json").write_text('{"model_type":"bert"}', encoding="utf-8")
        (encoder / "modules.json").write_text(json.dumps([
            {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
            {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
            {"idx": 2, "name": "2", "path": "2_Normalize", "type": "sentence_transformers.models.Normalize"},
        ]), encoding="utf-8")
        for path in (
            "1_Pooling/config.json", "config_sentence_transformers.json",
            "tokenizer_config.json", "tokenizer.json", "sentence_bert_config.json",
        ):
            (encoder / path).write_text("{}", encoding="utf-8")
        (encoder / "model_head.pkl").write_bytes(b"trainer only")
        (encoder / "private.csv").write_bytes(b"do not export")

    def build(self):
        with patch("tools.package_setfit.runtime_versions", return_value=VERSIONS):
            return build_bundle(self.source, self.target, version="1.2.3-pilot.1", rule_version="CRM-v1")

    def test_export_excludes_training_samples_and_redundant_head(self):
        manifest = self.build()
        self.assertEqual(validate_bundle(self.target), manifest)
        self.assertEqual(manifest["version"], "1.2.3-pilot.1")
        self.assertEqual(manifest["rule_version"], "CRM-v1")
        self.assertEqual(json.loads((self.target / "labels.json").read_text(encoding="utf-8")), LABELS)
        self.assertFalse((self.target / "samples.json").exists())
        self.assertFalse((self.target / "encoder" / "model_head.pkl").exists())
        self.assertFalse((self.target / "encoder" / "private.csv").exists())
        self.assertNotIn("private demo domain", json.dumps(manifest))

    def test_export_can_be_imported_outside_original_project(self):
        manifest = self.build()
        runtime = self.target / "inference.py"
        self.assertTrue(runtime.is_file())
        self.assertTrue((self.target / "example_client.py").is_file())
        self.assertTrue((self.target / "requirements.txt").is_file())
        code = runtime.read_text(encoding="utf-8")
        self.assertNotIn("from .", code)
        self.assertNotIn("from src", code)
        spec = importlib.util.spec_from_file_location("external_model_runtime", runtime)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(module.validate_bundle(self.target), manifest)
        with TestClient(module.create_app(ReadyModel(), token=TOKEN)) as client:
            response = client.post("/predict", headers={"Authorization": f"Bearer {TOKEN}"}, json={"text": "公开公告"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["label"], LABELS[0])

    def test_rejects_invalid_integrity_before_joblib_load(self):
        self.build()
        (self.target / "head.joblib").write_bytes(b"altered head")
        with patch("joblib.load") as load:
            with self.assertRaisesRegex(BundleError, "head.joblib"):
                load_bundle(self.target)
            load.assert_not_called()

    def test_rejects_unlisted_files_in_bundle(self):
        self.build()
        (self.target / "samples.json").write_bytes(b"extra package data")
        with self.assertRaisesRegex(BundleError, "samples.json"):
            validate_bundle(self.target)

    def test_runtime_bytecode_cache_does_not_invalidate_package(self):
        manifest = self.build()
        cache = self.target / '__pycache__'
        cache.mkdir()
        (cache / 'inference.cpython-312.pyc').write_bytes(b'generated runtime cache')
        self.assertEqual(validate_bundle(self.target), manifest)
        (cache / 'unlisted.pyc').write_bytes(b'unexpected')
        with self.assertRaisesRegex(BundleError, 'unlisted'):
            validate_bundle(self.target)

    def test_missing_encoder_files_leave_no_partial_output(self):
        (self.source / "encoder" / "tokenizer.json").unlink()
        with self.assertRaisesRegex(BundleError, "tokenizer.json"):
            self.build()
        self.assertFalse(self.target.exists())

    def test_publish_does_not_require_directory_rename(self):
        # A freshly written directory may be held open on Windows. Publishing
        # must not depend on renaming that directory, even if copying succeeds.
        with patch.object(Path, 'rename', side_effect=PermissionError(13, 'directory is held open')) as rename:
            manifest = self.build()
        rename.assert_not_called()
        self.assertEqual(validate_bundle(self.target), manifest)

    def test_failed_publication_removes_only_its_new_directory(self):
        from tools import package_setfit
        original_validate = package_setfit.validate_bundle
        def fail_destination(path):
            if Path(path) == self.target:
                raise BundleError('publication validation failed')
            return original_validate(path)
        with patch.object(package_setfit, 'validate_bundle', side_effect=fail_destination):
            with self.assertRaisesRegex(BundleError, 'publication validation failed'):
                self.build()
        self.assertFalse(self.target.exists())
        self.assertTrue((self.source / 'head.joblib').is_file())

    def test_concurrent_existing_output_is_never_overwritten_or_removed(self):
        from tools import package_setfit
        original_validate = package_setfit.validate_bundle
        def create_competing_output(path):
            result = original_validate(path)
            if Path(path) != self.target:
                self.target.mkdir()
                (self.target / 'owner.txt').write_text('another export owns this directory')
            return result
        with patch.object(package_setfit, 'validate_bundle', side_effect=create_competing_output):
            with self.assertRaises(FileExistsError):
                self.build()
        self.assertEqual((self.target / 'owner.txt').read_text(), 'another export owns this directory')

    def test_invalid_encoder_module_path_is_rejected(self):
        modules = self.source / "encoder" / "modules.json"
        raw = json.loads(modules.read_text(encoding="utf-8"))
        raw[1]["path"] = "../../"
        modules.write_text(json.dumps(raw), encoding="utf-8")
        with self.assertRaisesRegex(BundleError, "modules.json"):
            self.build()

    def test_api_requires_token_and_does_not_offer_training_routes(self):
        with TestClient(create_app(ReadyModel(), token=TOKEN)) as client:
            self.assertEqual(client.get("/health").status_code, 200)
            self.assertEqual(client.post("/predict", json={"text": "公开通知"}).status_code, 401)
            headers = {"Authorization": f"Bearer {TOKEN}"}
            prediction = client.post("/predict", headers=headers, json={"text": "公开通知"})
            self.assertEqual(prediction.status_code, 200)
            self.assertEqual(prediction.json()["label"], "L1 公开")
            self.assertEqual(prediction.json()["model_version"], "1.2.3-pilot.1")
            self.assertEqual(client.post("/predict", headers=headers, json={"text": " "}).status_code, 422)
            self.assertEqual(client.post("/predict", headers=headers, json={"text": "示例", "domain": "other"}).status_code, 422)
            for path in ("/fit", "/adapt", "/delete-domain", "/reason/reset", "/docs"):
                self.assertEqual(client.post(path, headers=headers, json={}).status_code, 404)


if __name__ == "__main__":
    unittest.main()
