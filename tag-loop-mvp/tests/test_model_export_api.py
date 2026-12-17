import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import MagicMock, patch
from zipfile import ZipFile

from fastapi.testclient import TestClient

from tests.http_client import APIClient
from src.app import TagStore, create_app
from src.services.bge_service import create_app as create_bge_app, _domain_key
from tests.test_app import FakeJevEngine, FakeNeuralLearner, FakeRAGService
from tests import test_inference_bundle as fixtures


class ModelExportServiceTests(unittest.TestCase):
    def setUp(self):
        fixtures.InferenceBundleTests.setUp(self)

    def service_client(self):
        self.model_root = self.root / 'models'
        self.model_root.mkdir()
        # Build the service fixture without renaming a directory of just-written
        # Python/model files, which Windows scanners may briefly hold open.
        shutil.copytree(self.source, self.model_root / _domain_key('CRM'))
        self.source = self.model_root / _domain_key('CRM')
        metadata = json.loads((self.source / 'metadata.json').read_text())
        metadata['domain'] = 'CRM'
        (self.source / 'metadata.json').write_text(json.dumps(metadata))
        service = MagicMock()
        service.lock = threading.RLock()
        self.service = service
        with patch('src.services.bge_service.BGEAdapterService', return_value=service), patch('src.services.bge_service.MODEL_ROOT', self.model_root):
            self.api = create_bge_app()
        return TestClient(self.api)

    def test_equivalent_root_path_does_not_hide_a_complete_model(self):
        from src.model_export import classification_export_status
        with self.service_client():
            # Like a Windows 8.3 temp directory, this path changes on resolve().
            alias = self.model_root / '..' / 'models'
            self.assertNotEqual(alias, alias.resolve())
            self.assertTrue(classification_export_status(alias, 'CRM')['ready'])
            self.assertFalse(classification_export_status(alias, 'other')['ready'])

    def test_status_is_scoped_and_never_trains(self):
        with self.service_client() as client:
            with patch('src.services.bge_service.MODEL_ROOT', self.model_root):
                ready = client.get('/models/export/status?domain=CRM')
                missing = client.get('/models/export/status?domain=other')
            self.assertEqual(ready.status_code, 200, ready.text)
            self.assertTrue(ready.json()['classification']['ready'])
            self.assertTrue(ready.json()['classification']['portable'])
            self.assertFalse(missing.json()['classification']['ready'])
            self.service.fit.assert_not_called()
            self.service.adapt.assert_not_called()

    def test_download_is_a_standalone_zip_without_samples(self):
        with self.service_client() as client, patch('src.services.bge_service.MODEL_ROOT', self.model_root), patch('tools.package_setfit.runtime_versions', return_value=fixtures.VERSIONS):
            response = client.get('/models/export', params={'domain': 'CRM', 'model_version': '1.0.0', 'rule_version': '制度-v1'})
            self.assertEqual(response.status_code, 200, response.text[:200] if response.status_code != 200 else '')
            from io import BytesIO
            with ZipFile(BytesIO(response.content)) as archive:
                names = archive.namelist()
                self.assertIn('inference.py', names)
                self.assertIn('encoder/2_Normalize/', names)
                self.assertNotIn('samples.json', names)
                self.assertNotIn('metadata.json', names)
                self.assertIsNone(archive.testzip())
            self.assertIn('no-store', response.headers['cache-control'])

    def test_other_library_metadata_cannot_be_exported_under_current_name(self):
        with self.service_client() as client, patch('src.services.bge_service.MODEL_ROOT', self.model_root):
            metadata = json.loads((self.source / 'metadata.json').read_text())
            metadata['domain'] = 'Other'
            (self.source / 'metadata.json').write_text(json.dumps(metadata))
            response = client.get('/models/export/status?domain=CRM')
            self.assertFalse(response.json()['classification']['ready'])

    def test_source_files_unchanged_after_export(self):
        from src.services.inference_service import measure
        with self.service_client() as client, patch('src.services.bge_service.MODEL_ROOT', self.model_root), patch('tools.package_setfit.runtime_versions', return_value=fixtures.VERSIONS):
            before = {p.name: measure(p) for p in self.source.rglob('*') if p.is_file()}
            response = client.get('/models/export', params={'domain': 'CRM', 'model_version': '1.0.0', 'rule_version': 'v1'})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(before, {p.name: measure(p) for p in self.source.rglob('*') if p.is_file()})

    def test_invalid_domain_or_version_never_selects_arbitrary_path(self):
        with self.service_client() as client, patch('src.services.bge_service.MODEL_ROOT', self.model_root):
            response = client.get('/models/export', params={'domain': '../source', 'model_version': '1.0.0', 'rule_version': 'v1'})
            self.assertEqual(response.status_code, 404)
            self.assertEqual(client.get('/models/export', params={'domain': 'CRM', 'model_version': '../x', 'rule_version': 'v1'}).status_code, 400)


class ModelExportProxyTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        store = self.store = TagStore(root / 'test.sqlite3', root / 'model.joblib')
        with patch.dict(os.environ, {'TAGLOOP_PILOT': '0', 'TAGLOOP_BGE_URL': 'http://127.0.0.1:4182'}), patch('src.bge_adapter.HTTPBGEAdapter.health', return_value=None):
            self.client = APIClient(create_app(store, jev_engine=FakeJevEngine(), neural_learner=FakeNeuralLearner(), rag_service=FakeRAGService()))

    def test_proxy_exports_selected_library_and_cleans_temporary_file(self):
        captured = []
        def download(_self, domain, destination, *, version, rule_version, kind):
            self.assertEqual((domain, version, rule_version, kind), ('CRM', '1.0.0', 'v1', 'classification'))
            destination.write_bytes(b'ZIP fixture')
            captured.append(destination)
        with patch('src.bge_adapter.HTTPBGEAdapter.download_export', download):
            response = self.client.get('/api/models/export?knowledge_base=CRM&model_version=1.0.0&rule_version=v1', buffered=True)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.content, b'ZIP fixture')
            response.close()
        self.assertFalse(captured[0].exists())

    def test_missing_library_is_rejected_before_service_request(self):
        with patch('src.bge_adapter.HTTPBGEAdapter.download_export') as download:
            self.assertEqual(self.client.get('/api/models/export?model_version=1.0.0&rule_version=v1').status_code, 400)
            download.assert_not_called()

    def test_status_handles_service_outage_without_claiming_a_model_exists(self):
        with patch('src.bge_adapter.HTTPBGEAdapter.export_status', side_effect=ConnectionError('offline')):
            response = self.client.get('/api/models/export/status?knowledge_base=CRM')
            self.assertEqual(response.status_code, 200)
            self.assertFalse(response.json()['classification']['ready'])
            self.assertFalse(response.json()['reason']['portable'])

    def test_failed_download_cleans_partial_file(self):
        captured = []
        def fail(_self, domain, destination, **options):
            destination.write_bytes(b'partial')
            captured.append(destination)
            raise ConnectionError('offline')
        with patch('src.bge_adapter.HTTPBGEAdapter.download_export', fail):
            response = self.client.get('/api/models/export?knowledge_base=CRM&model_version=1.0.0&rule_version=v1')
            self.assertEqual(response.status_code, 503)
        self.assertFalse(captured[0].exists())

    def test_pending_reason_reset_cannot_export_stale_adapter(self):
        self.store._set_setting('reason_models_reset_pending', '1')
        status = {'classification': {'ready': True, 'portable': True}, 'reason': {'ready': True, 'portable': True}}
        with patch('src.bge_adapter.HTTPBGEAdapter.export_status', return_value=status), patch('src.bge_adapter.HTTPBGEAdapter.download_export') as download:
            response = self.client.get('/api/models/export/status?knowledge_base=CRM')
            self.assertFalse(response.json()['reason']['ready'])
            self.assertFalse(response.json()['reason']['portable'])
            response = self.client.get('/api/models/export?knowledge_base=CRM&kind=reason&model_version=1.0.0&rule_version=v1')
            self.assertEqual(response.status_code, 409)
            download.assert_not_called()


if __name__ == '__main__':
    unittest.main()
