"""Portable reason bundles use fake files; these tests never load or train a model."""

from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from src.reason_learning import ReasonLearner


class ReasonExportTest(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.base = self.root / "base-source"
        self.base.mkdir()
        for name, data in {
            "config.json": b'{"model_type":"qwen2"}',
            "tokenizer.json": b'{"version":"1.0"}',
            "tokenizer_config.json": b'{"chat_template":"example"}',
            "model.safetensors": b"fake base weights; never load",
            "LICENSE": b"example license",
        }.items():
            (self.base / name).write_bytes(data)
        self.models = self.root / "adapters"
        self.models.mkdir()
        self.domain = "采购/../原始库"
        self.learner = ReasonLearner(self.models, self.base)

    def write_adapter(self, adapter_format=2, **metadata):
        self.learner._write_checkpoint(self.domain, {
            "format": adapter_format,
            "knowledge_base": self.domain,
            "base_signature": self.learner._base_signature(adapter_format),
            "sample_count": 3,
            "optimizer_steps": 3,
            "training_loss": 0.5,
            "trained_at": "2026-11-30T09:00:00+00:00",
            **metadata,
        }, b"fake adapter weights; never load")
        return self.learner._checkpoint_path(self.domain)

    def export(self, **kwargs):
        from src.reason_export import build_reason_bundle
        return build_reason_bundle(
            self.models, self.base, self.domain, self.root / "bundle",
            version="v3", rule_version="制度-2026.11", **kwargs,
        )

    def load_runtime(self):
        bundle = self.root / "bundle"
        spec = importlib.util.spec_from_file_location("test_portable_predict_reason", bundle / "predict_reason.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_missing_adapter_has_a_reviewable_export_status(self):
        from src.reason_export import reason_export_status
        status = reason_export_status(self.models, self.base, self.domain)
        self.assertFalse(status["ready"])
        self.assertFalse(status["portable"])
        self.assertEqual(status["reason"], "not_trained")
        self.assertTrue(status["message"])

    def test_status_uses_fixed_domain_hash_without_loading_ml_dependencies(self):
        from src.reason_export import reason_export_status
        self.write_adapter()
        with patch.object(ReasonLearner, "_dependencies_available", side_effect=AssertionError("no ML check")), \
             patch.object(ReasonLearner, "_load_base", side_effect=AssertionError("no model loading")), \
             patch.object(ReasonLearner, "train", side_effect=AssertionError("no training")):
            status = reason_export_status(self.models, self.base, self.domain)
        self.assertTrue(status["ready"])
        self.assertTrue(status["portable"])
        self.assertEqual(status["knowledge_base"], self.domain)

    def test_changed_base_is_not_exportable(self):
        from src.reason_export import reason_export_status
        self.write_adapter()
        (self.base / "tokenizer_config.json").write_bytes(b'{"chat_template":"changed"}')
        status = reason_export_status(self.models, self.base, self.domain)
        self.assertFalse(status["portable"])
        self.assertEqual(status["reason"], "base_model_changed")

    def test_repeated_status_reuses_base_content_hashes_until_files_change(self):
        from src import reason_learning
        from src.reason_export import reason_export_status
        self.write_adapter()
        with patch.object(reason_learning, "file_digest", wraps=reason_learning.file_digest) as hashes:
            self.assertTrue(reason_export_status(self.models, self.base, self.domain)["portable"])
            initial_reads = hashes.call_count
            self.assertGreater(initial_reads, 0)
            self.assertTrue(reason_export_status(self.models, self.base, self.domain)["portable"])
            self.assertEqual(hashes.call_count, initial_reads)
            (self.base / "config.json").write_bytes(b'{"model_type":"changed"}')
            self.assertFalse(reason_export_status(self.models, self.base, self.domain)["portable"])
            self.assertGreater(hashes.call_count, initial_reads)

    def test_legacy_timestamp_signature_is_ready_but_not_portable(self):
        from src.reason_export import ReasonExportError, reason_export_status
        self.write_adapter(adapter_format=1)
        status = reason_export_status(self.models, self.base, self.domain)
        self.assertTrue(status["ready"])
        self.assertFalse(status["portable"])
        self.assertEqual(status["reason"], "legacy_adapter_not_portable")
        with self.assertRaises(ReasonExportError):
            self.export()
        self.assertFalse((self.root / "bundle").exists())

    def test_bundle_contains_complete_inference_assets_and_no_business_samples(self):
        source = self.write_adapter()
        (self.models / "reviews.json").write_text('{"text":"PRIVATE REVIEW"}', encoding="utf-8")
        (self.base / ".cache").mkdir()
        (self.base / ".cache" / "download.lock").write_text("internal cache", encoding="utf-8")
        with patch.object(ReasonLearner, "_load_base", side_effect=AssertionError("no model loading")), \
             patch.object(ReasonLearner, "train", side_effect=AssertionError("no training")):
            manifest = self.export()
        bundle = self.root / "bundle"
        self.assertEqual((bundle / "adapter.zip").read_bytes(), source.read_bytes())
        self.assertEqual((bundle / "base" / "LICENSE").read_bytes(), b"example license")
        self.assertEqual(manifest["version"], "v3")
        self.assertEqual(manifest["rule_version"], "制度-2026.11")
        self.assertEqual(manifest["knowledge_base"], self.domain)
        self.assertFalse((bundle / "reviews.json").exists())
        self.assertFalse((bundle / "base" / ".cache").exists())
        self.assertIn("torch", (bundle / "requirements.txt").read_text(encoding="utf-8"))
        files = {path.relative_to(bundle).as_posix() for path in bundle.rglob("*") if path.is_file()}
        self.assertEqual(files, set(manifest["files"]) | {"manifest.json"})
        for relative, record in manifest["files"].items():
            contents = (bundle / relative).read_bytes()
            self.assertEqual(record["sha256"], sha256(contents).hexdigest())
            self.assertEqual(record["size"], len(contents))
            self.assertNotIn(b"PRIVATE REVIEW", contents)

    def test_copied_runtime_reads_original_adapter_and_generates_from_evidence(self):
        self.write_adapter()
        self.export()
        bundle = self.root / "bundle"
        for path in (bundle / "base").iterdir():
            os.utime(path, (1_700_000_000, 1_700_000_000))
        runtime = self.load_runtime()
        model = runtime.ReasonModel(bundle, device="cpu")
        metadata, weights = model._learner._read_checkpoint(self.domain, tensors=True)
        self.assertEqual(metadata["knowledge_base"], self.domain)
        self.assertEqual(weights, b"fake adapter weights; never load")
        self.assertEqual(model._learner._base_signature(), metadata["base_signature"])
        with patch.object(model._learner, "_dependencies_available", return_value=True), \
             patch.object(model._learner, "_generate", side_effect=lambda evidence, weights: "依据" + evidence["级别"]):
            self.assertEqual(model.generate({"text": "公开资料", "label": "L1"}), "依据L1")

    def test_runtime_and_cli_detect_corrupt_adapter_without_loading_a_model(self):
        self.write_adapter()
        self.export()
        bundle = self.root / "bundle"
        checked = subprocess.run(
            [sys.executable, str(bundle / "predict_reason.py"), "--verify-only"],
            capture_output=True, text=True, encoding="utf-8", check=False,
        )
        self.assertEqual(checked.returncode, 0, checked.stderr)
        self.assertTrue(json.loads(checked.stdout)["verified"])
        (bundle / "adapter.zip").write_bytes(b"corrupt")
        runtime = self.load_runtime()
        with self.assertRaises(ValueError):
            runtime.ReasonModel(bundle)
        failed = subprocess.run(
            [sys.executable, str(bundle / "predict_reason.py"), "--verify-only"],
            capture_output=True, text=True, encoding="utf-8", check=False,
        )
        self.assertNotEqual(failed.returncode, 0)
        self.assertEqual(json.loads(failed.stderr)["code"], "integrity_failed")

    def test_archive_with_extra_samples_is_not_exported(self):
        from src.reason_export import reason_export_status
        source = self.write_adapter()
        with ZipFile(source, "a") as archive:
            archive.writestr("samples.json", '[{"text":"private"}]')
        self.assertEqual(reason_export_status(self.models, self.base, self.domain)["reason"], "adapter_invalid")

    def test_adapter_metadata_cannot_smuggle_business_samples(self):
        from src.reason_export import reason_export_status
        self.write_adapter(samples=[{"text": "private"}])
        self.assertEqual(reason_export_status(self.models, self.base, self.domain)["reason"], "adapter_invalid")

    def test_adapter_metric_fields_cannot_smuggle_nested_samples(self):
        from src.reason_export import reason_export_status
        self.write_adapter(training_loss={"review": "private asset text"})
        self.assertEqual(reason_export_status(self.models, self.base, self.domain)["reason"], "adapter_invalid")

    def test_adapter_replaced_between_inspection_and_snapshot_is_not_published(self):
        from src import reason_export
        self.write_adapter()
        original_snapshot = reason_export._snapshot
        changed = []

        def replace_before_snapshot(path):
            if not changed:
                changed.append(True)
                self.write_adapter(base_signature="0" * 64)
            return original_snapshot(path)

        with patch.object(reason_export, "_snapshot", side_effect=replace_before_snapshot):
            with self.assertRaises(reason_export.ReasonExportError) as failed:
                self.export()
        self.assertEqual(failed.exception.code, "source_changed")
        self.assertFalse((self.root / "bundle").exists())

    def test_hardlinked_adapter_is_rejected(self):
        from src.reason_export import reason_export_status
        source = self.write_adapter()
        os.link(source, self.root / "external-adapter.zip")
        self.assertEqual(reason_export_status(self.models, self.base, self.domain)["reason"], "unsafe_path")

    def test_changed_source_during_copy_cleans_up_partial_output(self):
        from src import reason_export
        self.write_adapter()
        original_copy = reason_export._copy_verified

        def copy_then_change(source, destination, expected):
            original_copy(source, destination, expected)
            if source.name == "adapter.zip" or source.name.startswith("reason-"):
                (self.base / "model.safetensors").write_bytes(b"changed during export")

        with patch.object(reason_export, "_copy_verified", side_effect=copy_then_change):
            with self.assertRaises(reason_export.ReasonExportError) as failed:
                self.export()
        self.assertEqual(failed.exception.code, "source_changed")
        self.assertFalse((self.root / "bundle").exists())
        self.assertFalse(list(self.root.glob(".bundle.tmp-*")))

    def test_existing_output_is_preserved(self):
        from src.reason_export import ReasonExportError
        self.write_adapter()
        output = self.root / "bundle"
        output.mkdir()
        (output / "keep.txt").write_text("keep", encoding="utf-8")
        with self.assertRaises(ReasonExportError) as failed:
            self.export()
        self.assertEqual(failed.exception.code, "output_exists")
        self.assertEqual((output / "keep.txt").read_text(encoding="utf-8"), "keep")

    @unittest.skipUnless(os.name == "nt", "Windows transient sharing violations")
    def test_transient_windows_publish_lock_can_recover(self):
        from src import reason_export
        self.write_adapter()
        rename = os.rename
        failures = [True]

        def transient_rename(source, destination, **kwargs):
            if Path(source).name.startswith(".bundle.tmp-") and failures:
                failures.pop()
                raise PermissionError(13, "temporary scanner lock", str(source), 5)
            return rename(source, destination, **kwargs)

        with patch.object(reason_export.os, "rename", side_effect=transient_rename):
            self.export()
        self.assertTrue((self.root / "bundle" / "manifest.json").is_file())


if __name__ == "__main__":
    unittest.main()
