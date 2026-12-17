"""Original enterprise tables are checked before any batch is persisted."""

import csv
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from openpyxl import Workbook

from tests.http_client import APIClient
from src.app import TagStore, create_app
from src.table_import import prepare_import
from src.retrieval import RAGKnowledgeService
from tests.test_app import FakeJevEngine, FakeNeuralLearner
from tools.policy_pilot_smoke import wait_for_task


ROOT = Path(__file__).resolve().parents[1]
CRM = ROOT / "examples" / "retail-crm-demo"


class TableImportApiTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.store = TagStore(root / "records.sqlite3", root / "model.joblib")
        self.rag = RAGKnowledgeService(self.store.db_path, None, encoder_id="keyword-only")
        self.rag.add_document(
            title="澄禾零售 CRM 数据分类分级制度", version="v1", knowledge_base="CRM",
            content=(CRM / "01-分级制度.txt").read_text(encoding="utf-8-sig"),
        )
        environment = patch.dict(os.environ, {"TAGLOOP_PILOT": "1"})
        environment.start()
        self.addCleanup(environment.stop)
        self.client = APIClient(create_app(
            self.store, jev_engine=FakeJevEngine(), neural_learner=FakeNeuralLearner(), rag_service=self.rag,
        ))
        enabled = self.client.post("/api/governance/rules", data={
            "knowledge_base": "CRM", "version": "CRM-规则-v1",
            "file": (BytesIO((CRM / "02-企业规则.csv").read_bytes()), "rules.csv"),
        })
        self.assertEqual(enabled.status_code, 201, enabled.content)

    def upload(self, route, contents, filename="原表.csv", **values):
        data = {"knowledge_base": "CRM", **values}
        data.setdefault("defaults", json.dumps({"inventory_round": "第一期"}))
        data["file"] = (BytesIO(contents), filename)
        return self.client.post(route, data=data)

    def counts(self):
        with self.store.database() as connection:
            return tuple(connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                         for table in ("records", "asset_batches"))

    def test_field_inventory_preview_and_import_share_normalization(self):
        raw = '表名,字段名,字段注释\ncrm,email,\ncrm,x17,\n'.encode()
        first = self.upload('/api/batches/preview',raw).json()
        self.assertFalse(first['can_import'])
        self.assertEqual(self.counts(), (0,0))
        key = first['inventory']['groups'][0]['key']
        options = dict(table_defaults=json.dumps({key:{'owner':'客服部','purpose':'回访'}}),
                       descriptions=json.dumps({'3':'回访记录'}),mapping=json.dumps(first['mapping']))
        preview = self.upload('/api/batches/preview',raw,**options).json()
        self.assertTrue(preview['can_import'])
        self.assertEqual(self.upload('/api/batches/import',raw).status_code,400)
        self.assertEqual(self.counts(),(0,0))
        result = self.upload('/api/batches/import',raw,**options)
        self.assertEqual(result.status_code,202,result.content)
        wait_for_task(self.client,result.json()['task'])
        with self.store.database() as db:
            rows = db.execute('SELECT external_id,text,asset_context_json FROM records ORDER BY id').fetchall()
        self.assertEqual(rows[1]['external_id'],'crm.x17')
        self.assertEqual(rows[1]['text'],'回访记录')
        self.assertEqual(json.loads(rows[0]['asset_context_json'])['owner'],'客服部')
        self.assertEqual(rows[0]['text'],preview['inventory']['entries'][0]['description'])

    def test_preview_does_not_persist_or_schedule_analysis(self):
        response = self.upload("/api/batches/preview", "资产编号,数据描述\n001,客户邮箱\n".encode())
        self.assertEqual(response.status_code, 200, response.content)
        self.assertTrue(response.json()["can_import"], response.json())
        self.assertEqual(response.json()["total_rows"], 1)
        self.assertGreater(response.json()["warning_count"], 0)
        self.assertEqual(self.counts(), (0, 0))
        self.assertFalse(self.client.get("/api/state").json()["tasks"])

    def test_import_rechecks_file_instead_of_trusting_preview(self):
        good = "资产编号,数据描述\n001,客户邮箱\n".encode()
        self.assertTrue(self.upload("/api/batches/preview", good).json()["can_import"])
        response = self.upload("/api/batches/import", "资产编号,数据描述\n,客户邮箱\n".encode())
        self.assertEqual(response.status_code, 400, response.content)
        self.assertFalse(response.json()["preview"]["can_import"])
        self.assertEqual(self.counts(), (0, 0))

    def test_malformed_mapping_and_wrong_library_do_not_create_batches(self):
        contents = "资产编号,数据描述\n001,客户邮箱\n".encode()
        for extras in ({"mapping": "[]"}, {"mapping": '{"text":100}'},
                       {"header_row": "not-a-number"}, {"knowledge_base": "没有制度的库"}):
            with self.subTest(extras=extras):
                response = self.upload("/api/batches/import", contents, **extras)
                self.assertEqual(response.status_code, 400, response.content)
                self.assertEqual(self.counts(), (0, 0))

    def test_policy_removed_during_parse_cannot_create_a_batch(self):
        def remove_policy(*args, **kwargs):
            prepared = prepare_import(*args, **kwargs)
            with self.store.database() as connection:
                connection.execute("UPDATE knowledge_documents SET status='archived' WHERE knowledge_base='CRM'")
            return prepared

        with patch("src.app.prepare_import", side_effect=remove_policy):
            response = self.upload("/api/batches/import", self.xlsx(), filename="原表.xlsx")
            if response.status_code == 202:
                wait_for_task(self.client, response.json()["task"])
        self.assertEqual(response.status_code, 400, response.content)
        self.assertIn("制度", response.json()["error"])
        self.assertEqual(self.counts(), (0, 0))

    def test_bad_first_sheet_keeps_other_sheets_selectable(self):
        book = Workbook()
        first = book.active
        first.title = "历史记录"
        first.append(["资产编号", "数据描述"])
        for number in range(2001):
            first.append([f"H-{number}", "历史记录"])
        second = book.create_sheet("本期清单")
        second.append(["资产编号", "数据描述"])
        second.append(["001", "官网客服热线"])
        output = BytesIO()
        book.save(output)
        response = self.upload("/api/batches/preview", output.getvalue(), filename="多工作表.xlsx")
        self.assertEqual(response.status_code, 400, response.content)
        self.assertIn("preview", response.json())
        self.assertEqual(response.json()["preview"]["sheets"], ["历史记录", "本期清单"])
        self.assertFalse(response.json()["preview"]["can_import"])
        self.assertEqual(self.counts(), (0, 0))
        response = self.upload("/api/batches/preview", output.getvalue(), filename="多工作表.xlsx", sheet="本期清单")
        self.assertEqual(response.status_code, 200, response.content)
        self.assertTrue(response.json()["can_import"])

    def xlsx(self, *, path="crm.customer.hotline", number="001"):
        book = Workbook()
        sheet = book.active
        sheet.title = "资产清单"
        sheet.append(["原始导出，请核对后使用"])
        sheet.append(["资产编号", "数据描述", "资产路径", "申报类别", "业务用途", "责任部门", "共享范围", "内容版本"])
        sheet.append([number, "官网客服电话", path, "客服电话", "官网联系", "客服部", "对外", "r1"])
        output = BytesIO()
        book.save(output)
        return output.getvalue()

    def import_and_wait(self, contents, **extras):
        response = self.upload("/api/batches/import", contents, filename="企业原表.xlsx", **extras)
        self.assertEqual(response.status_code, 202, response.content)
        wait_for_task(self.client, response.json()["task"])
        batch = response.json()["batch_id"]
        row = self.client.get(f"/api/records?batch_id={batch}&status=all").json()["items"][0]
        return batch, row

    def test_chinese_xlsx_header_line_defaults_and_audited_export(self):
        batch, row = self.import_and_wait(self.xlsx())
        self.assertEqual(row["external_id"], "001")
        self.assertEqual(row["machine_label"], "L1 公开")
        self.assertEqual(len(self.client.get(f"/api/records?batch_id={batch}&status=bulk").json()["items"]), 1)
        saved = self.client.post(f'/api/records/{row["id"]}/review', json={
            "label": "L1 公开", "category": "客服电话", "reviewer": "原表验收员",
        })
        self.assertEqual(saved.status_code, 200, saved.content)
        self.assertTrue(wait_for_task(self.client, saved.json()["result"]["task"])["rag_indexed"])
        exported = self.client.get(f"/api/batches/{batch}/export.csv")
        rows = list(csv.DictReader(StringIO(exported.content.decode("utf-8-sig"))))
        self.assertEqual(rows[0]["external_id"], "001")
        self.assertEqual(rows[0]["reviewer"], "原表验收员")

    def test_missing_path_prevents_bulk_confirmation_and_cross_period_reuse(self):
        contents = self.xlsx(path="")
        batch, row = self.import_and_wait(contents)
        self.assertEqual(row["machine_label"], "L1 公开")
        self.assertFalse(self.client.get(f"/api/records?batch_id={batch}&status=bulk").json()["items"])
        saved = self.client.post(f'/api/records/{row["id"]}/review', json={
            "label": "L1 公开", "category": "客服电话", "reviewer": "原表验收员",
        })
        wait_for_task(self.client, saved.json()["result"]["task"])
        self.assertEqual(self.client.post(f"/api/batches/{batch}/publish", json={"publisher": "原表验收员"}).status_code, 200)
        next_batch, next_row = self.import_and_wait(contents, defaults=json.dumps({"inventory_round": "第二期"}))
        self.assertFalse(next_row["reviewed"])
        self.assertFalse(self.client.get(f"/api/records?batch_id={next_batch}&status=bulk").json()["items"])


if __name__ == "__main__":
    unittest.main()
