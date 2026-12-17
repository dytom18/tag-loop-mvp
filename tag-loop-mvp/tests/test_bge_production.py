from pathlib import Path
from tempfile import TemporaryDirectory
import io
import os
import unittest
from unittest.mock import patch

from tests.http_client import APIClient
from src.app import TagStore, create_app
from tests.test_app import FakeJevEngine, FakeNeuralLearner, FakeRAGService
from tools.policy_pilot_smoke import wait_for_task


class BgeProductionTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.store = TagStore(root / 'test.sqlite3', root / 'model.joblib')
        self.learner = FakeNeuralLearner()
        with patch.dict(os.environ, {'TAGLOOP_PILOT': '0', 'TAGLOOP_BGE_URL': ''}):
            self.client = APIClient(create_app(self.store, jev_engine=FakeJevEngine(),
                                     neural_learner=self.learner, rag_service=FakeRAGService()))

    def test_review_only_indexes_case_and_never_trains_model(self):
        ids = self.store.ingest_records([{'text': '内部预算', 'source': 'test'}])['record_ids']
        with patch.object(self.learner, 'learn', wraps=self.learner.learn) as learn:
            response = self.client.post(f'/api/records/{ids[0]}/review', json={'label': 'L2 内部'})
            self.assertEqual(response.status_code, 200)
            result = wait_for_task(self.client, response.json()['result']['task'])
        learn.assert_not_called()
        self.assertTrue(result['rag_indexed'])
        self.assertEqual(result['neural_learning']['reason'], 'explicit_training_only')

    def test_default_store_does_not_load_old_classifier(self):
        root = Path(self.temp.name)
        with patch.object(TagStore, '_load_model', side_effect=AssertionError('legacy load')):
            TagStore(root / 'another.sqlite3', root / 'old.joblib')

    def test_history_import_does_not_train_tfidf(self):
        source = 'text,label\n公开公告,L1 公开\n内部预算,L2 内部\n'.encode()
        with patch.object(self.store, 'train', side_effect=AssertionError('legacy train')):
            response = self.client.post('/api/import/training', data={'file': (io.BytesIO(source), 'samples.csv')})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.store.state()['stats']['labeled'], 2)

    def test_legacy_engines_and_training_entries_are_retired(self):
        for engine in ('online', 'lightweight'):
            result = self.client.post('/api/suggest', json={'text': '公开公告', 'engine': engine})
            self.assertEqual(result.status_code, 400)
        for path in ('/api/train', '/api/tasks/train-baseline', '/api/tasks/human-tuning', '/api/experiments/human-tuning'):
            self.assertEqual(self.client.post(path, json={}).status_code, 410)
        engines = self.client.get('/api/state').json()['engines']
        self.assertNotIn('online', engines)
        self.assertNotIn('lightweight', engines)

    def test_review_with_offline_model_still_indexes_without_training(self):
        ids = self.store.ingest_records([{'text': '内部预算', 'source': 'test'}])['record_ids']
        with patch.object(self.learner, 'learn', side_effect=ConnectionError('BGE offline')) as learning:
            response = self.client.post(f'/api/records/{ids[0]}/review', json={'label': 'L2 内部'})
            self.assertEqual(response.status_code, 200)
            result = wait_for_task(self.client, response.json()['result']['task'])
        self.assertTrue(result['rag_indexed'])
        self.assertTrue(result['online_learning']['skipped'])
        learning.assert_not_called()
        self.assertEqual(result['neural_learning']['reason'], 'explicit_training_only')
        self.assertFalse((Path(self.temp.name) / 'online_model.joblib').exists())

    def test_fusion_ignores_a_loaded_legacy_model_and_uses_no_tfidf_features(self):
        self.store.model = object()
        with patch('src.app.TfidfVectorizer', side_effect=AssertionError('legacy features')):
            response = self.client.post('/api/suggest', json={'text': '内部预算', 'engine': 'fusion'})
        self.assertEqual(response.status_code, 200)
        votes = response.json()['result']['prediction']['fusion']['model_votes']
        self.assertTrue(all(vote['engine_id'] not in {'online', 'lightweight'} for vote in votes))

    def test_model_ready_requires_a_trained_domain(self):
        with patch.object(self.learner, 'status', return_value={'available': True, 'running': True, 'domains': []}):
            self.assertFalse(self.client.get('/api/state').json()['model_ready'])
            self.assertFalse(self.client.get('/health').json()['model_ready'])


if __name__ == '__main__':
    unittest.main()
