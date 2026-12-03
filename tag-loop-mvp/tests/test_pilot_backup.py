from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from src.app import TagStore
from tools.pilot_backup import copy_database


class PilotBackupTests(unittest.TestCase):
    def test_backup_and_restore_preserve_confirmed_record_without_overwrite(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store = TagStore(root / "data" / "tagloop.sqlite3", root / "model.joblib")
            saved = store.add_analyzed_document(
                "CRM-001", "官网客服热线", {"label": "L1 公开", "confidence": 1.0},
                knowledge_base="CRM 测试库",
            )
            store.review_record(saved["record_id"], "L1 公开", reviewer="验收员")
            backup = root / "backups" / "2026-11-26.sqlite3"
            restored = root / "next-version" / "data" / "tagloop.sqlite3"
            copy_database(store.db_path, backup)
            copy_database(backup, restored)
            with closing(sqlite3.connect(restored)) as db:
                self.assertEqual(db.execute(
                    "SELECT human_label, reviewer FROM records WHERE id = ?", (saved["record_id"],),
                ).fetchone(), ("L1 公开", "验收员"))
            with self.assertRaises(FileExistsError):
                copy_database(backup, restored)

    def test_invalid_file_cannot_create_restore_target(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            src = root / "foreign.sqlite3"
            with closing(sqlite3.connect(src)) as db:
                db.execute("CREATE TABLE unrelated (id INTEGER)")
            dst = root / "data" / "tagloop.sqlite3"
            with self.assertRaises(ValueError):
                copy_database(src, dst)
            self.assertFalse(dst.exists())
