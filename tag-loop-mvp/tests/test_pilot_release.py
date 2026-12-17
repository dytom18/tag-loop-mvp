"""The pilot package preserves public sources and excludes operator data."""

from pathlib import Path
import json
import re
import shutil
import tempfile
import unittest
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
VERSION = "0.1.1-pilot.1"


class PilotReleaseTests(unittest.TestCase):
    def builder(self):
        # Show a failed requirement rather than an import error before the CLI exists.
        self.assertTrue((ROOT / "tools" / "build_pilot_release.py").is_file())
        from tools import build_pilot_release

        return build_pilot_release

    def copied_project(self, scratch):
        source = scratch / "project"
        source.mkdir()
        for name in ("src", "frontend", "ops", "docs", "examples", "tests", "tools"):
            shutil.copytree(ROOT / name, source / name, ignore=shutil.ignore_patterns("__pycache__", "node_modules"))
        for name in ("README.md", "start.bat", "stop.bat"):
            shutil.copy2(ROOT / name, source / name)
        return source

    def test_archive_is_reproducible_and_leaves_operator_data_out(self):
        builder = self.builder()
        with tempfile.TemporaryDirectory() as directory:
            scratch = Path(directory)
            source = self.copied_project(scratch)
            private_files = (
                "data/tagloop.sqlite3",
                "models/setfit/acme/samples.json",
                "vendor/jev/model/model/model.bin",
                "examples/retail-crm-demo/customers.csv",
                "docs/customer-notes.md",
                "tools/local_experiment.py",
                ".venv/pyvenv.cfg",
            )
            for name in private_files:
                file = source / name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text("operator data", encoding="utf-8")

            first = scratch / "first.zip"
            second = scratch / "second.zip"
            builder.build_release(source, first, VERSION)
            builder.build_release(source, second, VERSION)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            with ZipFile(first) as archive:
                self.assertTrue(set(private_files).isdisjoint(archive.namelist()))
                self.assertIn("examples/retail-crm-demo/03-第一期资产清单.csv", archive.namelist())
                self.assertIn("ops/install_pilot.ps1", archive.namelist())
            self.assertEqual(builder.verify_archive(first)["version"], VERSION)
            with self.assertRaises(FileExistsError):
                builder.build_release(source, first, VERSION)

    def test_verified_extracted_release_rejects_a_modified_source(self):
        builder = self.builder()
        with tempfile.TemporaryDirectory() as directory:
            scratch = Path(directory)
            package = scratch / "pilot.zip"
            builder.build_release(ROOT, package, VERSION)
            extracted = scratch / "installed"
            with ZipFile(package) as archive:
                archive.extractall(extracted)
            self.assertEqual(builder.verify_directory(extracted)["version"], VERSION)
            (extracted / "frontend" / "index.html").write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "frontend/index.html"):
                builder.verify_directory(extracted)

    def test_extra_archive_member_is_rejected(self):
        builder = self.builder()
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory) / "pilot.zip"
            builder.build_release(ROOT, package, VERSION)
            with ZipFile(package, "a") as archive:
                archive.writestr("data/tagloop.sqlite3", "not part of the release")
            with self.assertRaisesRegex(ValueError, "inventory"):
                builder.verify_archive(package)

    def test_current_source_verification_rejects_an_internally_valid_older_archive(self):
        builder = self.builder()
        with tempfile.TemporaryDirectory() as directory:
            scratch = Path(directory)
            source = self.copied_project(scratch)
            package = scratch / "pilot.zip"
            builder.build_release(source, package, VERSION)
            self.assertEqual(builder.verify_source(package, source)["version"], VERSION)
            script = source / "frontend" / "src" / "App.vue"
            script.write_text(script.read_text(encoding="utf-8") + "\n// New review handling\n", encoding="utf-8")
            self.assertEqual(builder.verify_archive(package)["version"], VERSION)
            with self.assertRaisesRegex(ValueError, "frontend/src/App.vue"):
                builder.verify_source(package, source)

    def test_release_carries_rule_detection_and_excludes_removed_uie_components(self):
        builder = self.builder()
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory) / "pilot.zip"
            builder.build_release(ROOT, package, VERSION)
            with ZipFile(package) as archive:
                names = set(archive.namelist())
            self.assertIn("src/sensitive_rules.py", names)
            self.assertTrue(names.isdisjoint({
                "src/entity_extractor.py", "ops/setup_uie.ps1",
                "ops/requirements/requirements-uie.txt", "tools/download_uie_model.py",
            }))

    def test_archive_includes_current_vue_imports_and_linked_crm_evidence(self):
        builder = self.builder()
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory) / 'pilot.zip'
            builder.build_release(ROOT, package, VERSION)
            with ZipFile(package) as archive:
                names = set(archive.namelist())
                missing = set()
                for name in names:
                    if name.startswith('frontend/src/') and name.endswith(('.vue', '.js')):
                        source = archive.read(name).decode('utf-8-sig')
                        for target in re.findall(r'''\bfrom\s+["'](\.[^"']+)["']''', source):
                            dependency = (ROOT / name).parent / target
                            if dependency.resolve().relative_to(ROOT).as_posix() not in names:
                                missing.add(target)
                readme = archive.read('README.md').decode('utf-8-sig')
                missing.update(path for path in re.findall(r'\]\((docs/[^)]+)\)', readme) if path not in names)
                self.assertFalse(missing, sorted(missing))

    def test_legacy_static_pilot_still_verifies_but_is_not_current_source(self):
        builder = self.builder()
        # The 0.1.1 pilot shipped the static UI before the Vue and Excel migration.
        legacy = builder.LEGACY_STATIC_FILES
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory) / 'old.zip'
            payload = {name: name.encode('utf-8') for name in legacy}
            manifest = {'format': 1, 'version': VERSION, 'files': {name: builder._info(data) for name, data in payload.items()}}
            with ZipFile(package, 'w') as archive:
                for name, data in payload.items():
                    archive.writestr(name, data)
                archive.writestr(builder.MANIFEST, json.dumps(manifest))
            self.assertEqual(builder.verify_archive(package), manifest)
            with self.assertRaisesRegex(ValueError, 'older release inventory'):
                builder.verify_source(package, ROOT)

    def test_format_two_pilot_verifies_without_new_fastapi_helper(self):
        builder = self.builder()
        self.assertNotIn('src/http_support.py', builder.LEGACY_V2_FILES)
        self.assertIn('src/http_support.py', builder.FILES)
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory) / 'format-two.zip'
            payload = {name: name.encode('utf-8') for name in builder.LEGACY_V2_FILES}
            manifest = {'format': 2, 'version': VERSION, 'files': {
                name: builder._info(data) for name, data in payload.items()
            }}
            with ZipFile(package, 'w') as archive:
                for name, data in payload.items():
                    archive.writestr(name, data)
                archive.writestr(builder.MANIFEST, json.dumps(manifest))
            self.assertEqual(builder.verify_archive(package), manifest)
            with self.assertRaisesRegex(ValueError, 'older release inventory'):
                builder.verify_source(package, ROOT)
