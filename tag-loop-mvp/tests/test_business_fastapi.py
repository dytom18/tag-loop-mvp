from pathlib import Path
import tempfile
import unittest

from fastapi import FastAPI
from starlette.testclient import TestClient

from src.app import TagStore, create_app
from tests.test_app import FakeJevEngine, FakeNeuralLearner, FakeRAGService


class BusinessFastAPITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        app = create_app(TagStore(root / 'records.sqlite3', root / 'unused.joblib'),
                         jev_engine=FakeJevEngine(), neural_learner=FakeNeuralLearner(),
                         rag_service=FakeRAGService())
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def test_malformed_multipart_uses_the_business_error_envelope(self):
        response = self.client.post('/api/import/records', content=b'bad upload',
                                    headers={'content-type': 'multipart/form-data'})
        self.assertEqual(response.status_code, 400)
        self.assertIn('error', response.json())
        self.assertIn('boundary', response.json()['error'])

    def test_head_preserves_get_status_and_download_headers(self):
        for path in ('/health', '/api/templates/training.csv', '/api/export.csv',
                     '/api/templates/missing.csv', '/api/records/999'):
            with self.subTest(path=path):
                get = self.client.get(path)
                head = self.client.head(path)
                self.assertEqual(head.status_code, get.status_code)
                self.assertEqual(head.headers.get('content-type'), get.headers.get('content-type'))
                self.assertEqual(head.headers.get('content-disposition'), get.headers.get('content-disposition'))
                self.assertEqual(head.content, b'')

    def test_business_routes_are_native_asgi_and_documented(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            app = create_app(TagStore(root / 'records.sqlite3', root / 'unused.joblib'),
                             jev_engine=FakeJevEngine(), neural_learner=FakeNeuralLearner(),
                             rag_service=FakeRAGService())
            self.assertIsInstance(app, FastAPI)
            with TestClient(app) as client:
                self.assertEqual(client.get('/health').json()['status'], 'ok')
                schema = client.get('/openapi.json').json()
                self.assertIn('/api/records/{record_id}/review', schema['paths'])
                self.assertEqual(client.post('/api/records/999/review', json={'label':'L3 敏感'}).status_code, 404)
                self.assertIn('error', client.get('/api/records/999').json())
