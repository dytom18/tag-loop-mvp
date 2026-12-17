import csv
from io import StringIO, BytesIO
import json
import os
import unittest
from unittest.mock import patch

from openpyxl import Workbook
from tests import test_table_import_api as fixtures
from tests.http_client import APIClient
from src.app import create_app
from tools.policy_pilot_smoke import wait_for_task


class AgentTests(unittest.TestCase):
    upload = fixtures.TableImportApiTests.upload

    def setUp(self):
        fixtures.TableImportApiTests.setUp(self)
        self.pilot = self.client
        with patch.dict(os.environ, TAGLOOP_PILOT="0", TAGLOOP_BGE_URL=""):
            self.client = APIClient(create_app(self.store, fixtures.FakeJevEngine(),
                fixtures.FakeNeuralLearner(), self.rag))

    def test_existing_review_history_can_be_excluded_from_training(self):
        with self.store.database() as db:
            db.executemany("""
                INSERT INTO records(text, knowledge_base, split, reviewed, human_label,
                                    review_action, review_note, exclude_from_training, created_at)
                VALUES (?, 'CRM', 'review', 1, 'L2 内部', ?, '核对制度', ?, '2026')
            """, [("清零前审核", "accepted", 1), ("清零后沿用", "inherited", 0),
                  ("清零后新审核", "accepted", 0)])
        self.assertEqual(self.store.knowledge_base_training_data("CRM"), [("清零后新审核", "L2 内部")])
        self.assertEqual([item["text"] for item in self.store.reason_training_samples("CRM")], ["清零后新审核"])
        self.assertEqual(len(self.store.reviewed_examples(knowledge_base="CRM")), 3)

    def test_latest_review_wins_even_when_older_row_is_reviewed_last(self):
        with self.store.database() as db:
            ids = [db.execute("""
                INSERT INTO records(text, knowledge_base, split, confidence, created_at)
                VALUES ('个人邮箱', 'CRM', 'review', ?, '2026')
            """, (confidence,)).lastrowid for confidence in (0.2, 0.9)]
        with patch("src.app.now_iso", return_value="2026-12-01T00:00:00+00:00"):
            self.store.review_record(ids[1], "L2 内部", "旧判断")
            self.store.review_record(ids[0], "L3 敏感", "核实为个人邮箱")
        expected = [("个人邮箱", "L3 敏感")]
        self.assertEqual(self.store.knowledge_base_training_data("CRM"), expected)
        self.assertEqual(self.store._training_samples(), expected)
        self.assertEqual(self.store.human_tuning_data()["corrections"][-1]["label"], "L3 敏感")

    def test_answers_stay_with_original_rows_after_filling_in_purpose(self):
        raw = ("资产编号,数据描述,资产路径,申报类别,业务用途,责任部门,共享范围,内容版本\n"
               "P1,官网客服热线,crm.pub.a,客服电话,,客服部,对外,r1\n"
               "P2,分店客服热线,crm.pub.b,客服电话,官网服务联系,客服部,对外,r1\n").encode()
        def preview(answers):
            return self.upload("/api/batches/preview", raw, agent="1", answers=json.dumps(answers))
        missing, approved = preview({}).json()["questions"]
        answers = {missing["key"]: {"purpose":"官网服务联系"}, approved["key"]: {"approval":"yes"}}
        response = preview(answers)
        self.assertEqual(response.status_code, 200, response.content)
        conditions = {q["key"]: [r["id"] for r in q["items"]]
                      for q in response.json()["questions"] if "conditions" in q}
        self.assertEqual(conditions.pop(approved["key"]), ["P2"])
        self.assertEqual(list(conditions.values()), [["P1"]])

    def test_ask_about_policy_before_import_and_keep_exceptions_separate(self):
        raw = ("资产编号,数据描述,资产路径,申报类别,业务用途,责任部门,共享范围,内容版本\n"
               "P1,官网客服热线,crm.pub.a,客服电话,官网服务联系,客服部,对外,r1\n"
               "P2,分店客服热线,crm.pub.b,客服电话,官网服务联系,客服部,对外,r1\n"
               "P3,客服电话未获批准,crm.pub.c,客服电话,官网服务联系,客服部,对外,r1\n"
               "P4,客服电话已获批准并在官网公示,crm.pub.d,客服电话,官网服务联系,客服部,对外,r1\n"
               "P5,官网客服热线,crm.other.e,客服电话,官网服务联系,客服部,对外,r1\n"
               "E1,联系邮箱,crm.mail.x,电子邮箱,售后回访,客服部,内部,r1\n").encode()
        def upload(answers):
            return self.upload("/api/batches/import", raw, agent="1", answers=json.dumps(answers))
        self.assertNotIn("questions", self.upload("/api/batches/preview", raw).json())
        first, other, mail = self.upload("/api/batches/preview", raw, agent="1").json()["questions"]
        self.assertEqual([i["id"] for i in first["items"]], ["P1", "P2"])
        self.assertEqual(set(first["conditions"]), {"approval", "publication"})
        self.assertIn("批准并公示", first["clause"])
        self.assertEqual(other["items"][0]["id"], "P5")
        self.assertEqual(list(mail["conditions"]), ["personal_mail"])
        for bad in ({"approval": "L1"}, {"purpose": "覆盖"}, {"separate":{"2":{}}},
                    {"separate":{"0":{"fake":"yes"}}}, {"approval":True}):
            self.assertEqual(upload({first["key"]: bad}).status_code, 400)
        yes = {"approval":"yes", "publication":"yes"}
        answers = {first["key"]: {**yes, "separate":{"1":{"approval":"no"}}},
                   mail["key"]:{"personal_mail":"yes"}}
        result = upload(answers).json()
        wait_for_task(self.client, result["task"])
        batch = result["batch_id"]
        items = self.client.get(f"/api/records?batch_id={batch}&status=bulk").json()["items"]
        self.assertEqual({i["external_id"] for i in items}, {"P1", "P4"})
        with self.store.database() as db:
            stored = {r["external_id"]:json.loads(r["asset_context_json"]) for r in
                      db.execute("SELECT * FROM records WHERE batch_id=?", (batch,))}
        self.assertEqual(stored["P1"]["condition_answers"], yes)
        self.assertEqual(stored["P2"]["condition_answers"], {"approval":"no"})
        self.assertNotIn("condition_answers", stored["P5"])
        self.assertNotIn("condition_answers", stored["P3"])
        self.assertEqual(stored["P1"]["purpose"], "官网服务联系")
        exported = self.client.get(f"/api/batches/{batch}/export.csv")
        reasons = {r["external_id"]:r["review_reasons"] for r in
                   csv.DictReader(StringIO(exported.content.decode("utf-8-sig")))}
        self.assertIn("已对外公示", reasons["P1"])
        self.assertIn("未获批准", reasons["P2"])
        self.client.post("/api/governance/rules", data={
            "knowledge_base":"CRM", "version":"v2",
            "file":(BytesIO((fixtures.CRM / "02-企业规则.csv").read_bytes()), "rules.csv")})
        self.assertEqual(upload(answers).status_code, 400)

    def test_only_ask_for_outstanding_conditions(self):
        raw = ("资产编号,数据描述,资产路径,申报类别,业务用途,责任部门,共享范围,内容版本\n"
               "P1,客服热线已经获批准,crm.pub.a,客服电话,官网服务联系,客服部,对外,r1\n"
               "P2,客服热线已在官网公示,crm.pub.b,客服电话,官网服务联系,客服部,对外,r1\n"
               "P3,客服热线正在审批,crm.pub.c,客服电话,官网服务联系,客服部,对外,r1\n").encode()
        first, second = self.upload("/api/batches/preview",raw,agent="1").json()["questions"]
        self.assertEqual(list(first["conditions"]), ["publication"])
        self.assertEqual(list(second["conditions"]), ["approval"])
        self.assertEqual([len(q["items"]) for q in (first, second)], [1, 1])

    def test_questions_follow_missing_fields_and_respect_row_exceptions(self):
        raw = ("资产编号,数据描述,资产路径,申报类别,责任部门,共享范围,内容版本\n"
               "P1,官网客服热线,crm.pub.a,客服电话,客服部,对外,r1\n"
               "P2,店铺客服热线,crm.pub.b,客服电话,客服部,对外,r1\n").encode()
        def preview(answers):
            return self.upload("/api/batches/preview", raw, agent="1", answers=json.dumps(answers))
        q, = preview({}).json()["questions"]
        answers = {q["key"]: {"purpose":"官网服务联系","separate":{"1":{}}}}
        original, follow = preview(answers).json()["questions"]
        self.assertEqual(q["key"], original["key"])
        self.assertFalse(original["complete"])
        self.assertEqual([i["id"] for i in follow["items"]], ["P1"])
        answers[follow["key"]] = {"approval":"yes"}
        answers[q["key"]]["purpose"] = "其他用途"
        self.assertEqual(preview(answers).status_code, 400)

    def test_excel_to_export(self):
        book = Workbook()
        sheet = book.active
        sheet.append(["资产编号","数据描述","资产路径","申报类别","业务用途","责任部门","共享范围","内容版本"])
        for i in range(2):
            sheet.append([f"S{i}", "门店日营业统计", f"crm.stats.day{i}", "运营统计", "", "运营部", "内部", "r1"])
        sheet.append(["P1","官网客服电话已公示但未获批准","crm.contacts.tel","客服电话","官网服务联系","客服部","对外","r1"])
        sheet.append(["E1","客户个人邮箱","crm.contacts.mail","电子邮箱","售后回访","客服部","内部","r1"])
        data = BytesIO()
        book.save(data)
        raw = data.getvalue()
        q, = self.upload("/api/batches/preview", raw, "test.xlsx", agent="1").json()["questions"]
        self.assertEqual(len(q["items"]),2)
        self.assertEqual(list(q["missing"]), ["purpose"])
        for invalid in [{"stale": {"purpose":"运营"}}, {q["key"]:{"owner":"他人"}}]:
            self.assertEqual(self.upload("/api/batches/import",raw,"test.xlsx",agent="1",
                                         answers=json.dumps(invalid)).status_code,400)
        result = self.upload("/api/batches/import",raw,"test.xlsx",agent="1",
                             answers=json.dumps({q["key"]:{"purpose":"门店运营复盘"}})).json()
        wait_for_task(self.client,result["task"])
        batch = result["batch_id"]
        path = f"/api/batches/{batch}"
        kb = {"knowledge_base":"CRM"}
        def plan():
            return self.client.post(path+"/agent-plan",json=kb).json()
        def finish(summary):
            return self.client.post(path+"/agent-confirm",json={**kb,"reviewer":"验收","token":summary["token"]})
        self.assertEqual(self.client.post(path+"/agent-plan",json={"knowledge_base":"其他"}).status_code,404)
        self.assertGreaterEqual(self.pilot.post(path+"/agent-plan",json=kb).status_code,400)
        before = plan()
        self.assertEqual((before["individual"], before["regular"],before["waiting"]),(2,2,0),before)
        regular = self.client.get(f"/api/records?batch_id={batch}&status=bulk").json()["items"]
        self.assertEqual([self.store.get_record(r["id"])["fusion"]["agent"]["workflow"]
                          for r in regular], ["direct", "direct"])
        self.assertEqual(finish(before).status_code,409)
        items = self.client.get(f"/api/records?batch_id={batch}&status=individual").json()["items"]
        self.assertEqual({r["external_id"] for r in items},{"P1","E1"})
        for item in items:
            record = self.store.get_record(item["id"])
            self.assertTrue(record["fusion"]["agent"]["steps"])
            if item["external_id"]=="P1":
                self.assertFalse(record["fusion"]["agent"]["verified"])
                self.assertEqual(record["fusion"]["agent"]["workflow"], "langgraph")
            response = self.client.post(f"/api/records/{item['id']}/review",json={
                "label":"L3 敏感","reviewer":"验收","note":"未获批，人工核对","category":record["governance"]["category"]})
            self.assertEqual(response.status_code,200,response.content)
            wait_for_task(self.client,response.json()["result"]["task"])
        self.assertEqual(finish(before).status_code,409)
        final = plan()
        self.assertEqual(final["individual"],0)
        completed = finish(final)
        self.assertEqual(completed.status_code,200)
        for task_id in completed.json()["task_ids"]:
            wait_for_task(self.client, {"id":task_id})
        exported = self.client.get(path+"/export.csv")
        rows = list(csv.DictReader(StringIO(exported.content.decode("utf-8-sig"))))
        self.assertEqual(len(rows),4)
        self.assertTrue(all(row["reviewer"]=="验收" and row["published_at"] for row in rows))
        self.assertEqual([r["purpose"] for r in rows if r["external_id"].startswith("S")],["门店运营复盘"]*2)
        self.assertEqual(next(r for r in rows if r["external_id"]=="P1")["final_label"],"L3 敏感")
        self.assertEqual(finish(final).status_code,409)
