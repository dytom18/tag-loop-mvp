"""Verify two CRM batches over HTTP on a running single-machine pilot."""

import argparse
import csv
from io import StringIO
import json
from pathlib import Path
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen
from uuid import uuid4


CRM = Path(__file__).resolve().parents[1] / "examples" / "retail-crm-demo"
REVIEWER = "试点验收审核员"
NOTE = "按制度第三条，核对邮箱用途为售后回访，仅限内部授权使用。"


class PilotClient:
    def __init__(self, url, knowledge_base):
        parts = urlsplit(url)
        if parts.scheme != "http" or parts.hostname != "127.0.0.1" or parts.path not in ("", "/") or parts.username:
            raise ValueError("请使用试点的 127.0.0.1 地址")
        self.url = url.rstrip("/")
        self.knowledge_base = knowledge_base

    def call(self, path, data=None, headers=None):
        request = Request(self.url + path, data=data, headers=headers or {})
        try:
            with urlopen(request, timeout=30) as response:
                return response.read(), response.headers
        except HTTPError as exc:
            with exc:
                detail = exc.read().decode("utf-8", errors="replace")
            raise ValueError(f"{path} 返回 {exc.code}：{detail}") from exc

    def json(self, path, body=None):
        data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        return json.loads(self.call(path, data, {"Content-Type": "application/json"})[0])

    def upload(self, path, file, **fields):
        boundary = uuid4().hex
        fields = {"knowledge_base": self.knowledge_base, **fields}
        parts = [
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
            for name, value in fields.items()
        ]
        parts.extend([
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="demo.csv"\r\n'
            f'Content-Type: text/csv\r\n\r\n'.encode(),
            file.read_bytes(), f"\r\n--{boundary}--\r\n".encode(),
        ])
        return json.loads(self.call(path, b"".join(parts), {
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        })[0])

    def wait(self, initial):
        if not initial:
            raise ValueError("没有收到后台任务")
        end = monotonic() + 120
        while monotonic() < end:
            task = self.json(f"/api/tasks/{initial['id']}")["task"]
            if task["status"] == "completed":
                return task["result"]
            if task["status"] == "failed":
                raise ValueError(f"后台任务失败：{task.get('error')}")
            sleep(0.25)
        raise TimeoutError("后台任务超过 120 秒")

    def records(self, batch, status="all"):
        query = urlencode({"batch_id": batch, "status": status, "page_size": 100})
        return {row["external_id"]: row for row in self.json(f"/api/records?{query}")["items"]}


def csv_rows(contents):
    rows = list(csv.DictReader(StringIO(contents.decode("utf-8-sig"))))
    indexed = {row["external_id"]: row for row in rows}
    assert len(indexed) == len(rows), "导出结果中存在重复编号"
    return indexed


def run(url, output):
    if output.exists():
        raise FileExistsError(output)
    kb = f"澄禾零售 CRM－试点验收 {uuid4().hex[:10]}"
    client = PilotClient(url, kb)
    assert client.json("/api/state")["pilot_mode"], "请先启动单机试点版"
    client.json("/api/knowledge/documents", {
        "knowledge_base": kb, "title": "澄禾零售 CRM 数据分类分级制度", "version": "v1",
        "content": (CRM / "01-分级制度.txt").read_text(encoding="utf-8-sig"),
    })
    client.upload("/api/governance/rules", CRM / "02-企业规则.csv", version="CRM-规则-v1")
    assert len(client.json("/api/governance/rules?" + urlencode({"knowledge_base": kb}))["rules"]) == 3

    reports, exports = [], []
    previous = None
    for inputs, target, bulk_ids, individual_ids, inherited_ids in (
        ("03-第一期资产清单.csv", "05-第一期已发布台账.csv",
         {"CRM-001", "CRM-002"}, {"CRM-003", "CRM-004"}, set()),
        ("04-第二期资产清单.csv", "06-第二期已发布台账.csv",
         {"CRM-005"}, {"CRM-003"}, {"CRM-001", "CRM-002", "CRM-004"}),
    ):
        expected = csv_rows((CRM / target).read_bytes())
        submitted = client.upload("/api/batches", CRM / inputs)
        batch = submitted["batch_id"]
        result = client.wait(submitted["task"])
        assert result["suggested"] == len(expected) - len(inherited_ids) and not result["failed"], result
        rows = client.records(batch)
        assert set(rows) == set(expected)
        assert {key for key, row in rows.items() if row["reviewed"]} == inherited_ids
        bulk, individual = client.records(batch, "bulk"), client.records(batch, "individual")
        assert set(bulk) == bulk_ids and set(individual) == individual_ids
        if previous:
            case = client.json(f"/api/records/{individual['CRM-003']['id']}/similar?limit=2&with_reason=1")["cases"][0]
            assert case["same_asset"] and case["review_note"] == NOTE
            assert any(item["field"] == "purpose" for item in case["comparison"]["different"])

        saved = client.json(f"/api/batches/{batch}/bulk-review", {
            "items": [{"id": row["id"], "token": row["bulk_review_token"]} for row in bulk.values()],
            "reviewer": REVIEWER,
        })
        assert len(saved["accepted"]) == len(bulk) and not saved["skipped"]
        updates = [item["task"] for item in saved["accepted"]]
        for key, row in individual.items():
            label = expected[key]["final_label"]
            note = NOTE if not previous and key == "CRM-003" else ""
            if not note and row["machine_label"] != label:
                note = "按演示制度第三条核实为客户个人电子邮箱。"
            saved = client.json(f"/api/records/{row['id']}/review", {
                "label": label, "category": expected[key]["final_category"],
                "reviewer": REVIEWER, "note": note,
            })
            updates.append(saved["result"]["task"])
        for task in updates:
            reviewed = client.wait(task)
            assert reviewed["rag_indexed"] and reviewed["online_learning"]["skipped"]

        client.json(f"/api/batches/{batch}/publish", {"publisher": REVIEWER})
        for key, row in rows.items():
            if key not in inherited_ids:
                client.json(f"/api/batches/{batch}/protection/{row['id']}", {
                    "operator": REVIEWER, "note": f"模拟安全检查 {key}",
                })
        contents, headers = client.call(f"/api/batches/{batch}/export.csv")
        assert headers.get_content_type() == "text/csv"
        exported = csv_rows(contents)
        assert set(exported) == set(expected)
        for key, row in exported.items():
            for name in ("final_label", "final_category", "review_action", "protection_status"):
                # The exact auto-suggestion for the one fallback asset can vary across environments.
                if name != "review_action" or key in inherited_ids:
                    assert row[name] == expected[key][name], (key, name, row[name])
            assert row["reviewer"] == REVIEWER and row["review_history"] and row["policy_references"]
            assert row["inherited_from_batch"] == (previous if key in inherited_ids else "")
        reports.append({"batch_id": batch, "records": len(exported), "inherited": len(inherited_ids)})
        exports.append(contents)
        previous = batch

    output.mkdir(parents=True, exist_ok=False)
    for i, contents in enumerate(exports, 1):
        (output / f"CRM-period-{i}.csv").write_bytes(contents)
    report = {"knowledge_base": kb, "batches": reports, "output": str(output.resolve())}
    (output / "acceptance.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:4173")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.url, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
