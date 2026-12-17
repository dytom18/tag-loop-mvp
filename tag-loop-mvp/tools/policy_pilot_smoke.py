"""Run the enterprise CSV workflow with live JEV and BGE inference and isolated storage."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time

from fastapi.testclient import TestClient


ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.app import TagStore, create_app
from src.bge_adapter import HTTPBGEAdapter
from src.local_engine import EngineUnavailable, JevDecisionEngine
from src.neural_learning import NeuralKnowledgeLearner
from src.retrieval import RAGKnowledgeService


class RunningJevEngine(JevDecisionEngine):
    """Use an existing inference server without starting or altering it."""

    def ensure_ready(self, timeout: float = 24.0) -> dict:
        health = self.health(cache_seconds=0)
        if not health:
            raise EngineUnavailable(f"测试需要已运行的 JEV 服务：{self.base_url}")
        return health


def wait_for_task(client, task):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        task = client.get(f"/api/tasks/{task['id']}").json()["task"]
        if task["status"] == "completed":
            return task["result"]
        if task["status"] == "failed":
            raise RuntimeError(task)
        time.sleep(0.1)
    raise TimeoutError(task)


def import_batch(client, source, knowledge_base):
    response = client.post(
        "/api/batches", data={"knowledge_base": knowledge_base},
        files={"file": ("spot_check_20.csv", source, "text/csv")},
    )
    assert response.status_code == 202, response.json()
    return response.json()


def export_batch(client, batch_id):
    response = client.get(f"/api/batches/{batch_id}/export.csv")
    assert response.status_code == 200, response.json()
    return list(csv.DictReader(io.StringIO(response.content.decode("utf-8-sig"))))


def check_round_trip(client, run_dir, knowledge_base):
    source = (run_dir / "spot_check_20.csv").read_bytes()
    input_rows = list(csv.DictReader(io.StringIO(source.decode("utf-8-sig"))))
    truth = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))["ground_truth"]
    submitted = import_batch(client, source, knowledge_base)
    batch_id = submitted["batch_id"]
    summary = wait_for_task(client, submitted["task"])
    print("Analysis:", summary, flush=True)
    assert summary["suggested"] == len(input_rows) and not summary["failed"]

    duplicate = import_batch(client, source, knowledge_base)
    assert duplicate["batch_id"] == batch_id and duplicate["task"] is None
    assert all(not row["final_label"] for row in export_batch(client, batch_id))

    query = client.get(f"/api/records?batch_id={batch_id}&page_size=100").json()
    assert query["total"] == len(input_rows) == len(query["items"])
    bulk = client.get(f"/api/records?batch_id={batch_id}&status=bulk&page_size=100").json()
    individual = client.get(f"/api/records?batch_id={batch_id}&status=individual&page_size=100").json()
    bulk_ids = {row["id"] for row in bulk["items"]}
    individual_ids = {row["id"] for row in individual["items"]}
    assert bulk_ids and individual_ids and not bulk_ids.intersection(individual_ids)
    assert bulk_ids | individual_ids == {row["id"] for row in query["items"]}
    assert all(row["machine_label"] == truth[row["external_id"]] for row in bulk["items"])
    reviewer = "试点流程验证"
    selection = [{"id": row["id"], "token": row["bulk_review_token"]} for row in bulk["items"]]
    response = client.post(f"/api/batches/{batch_id}/bulk-review", json={
        "items": selection,
        "reviewer": reviewer,
    })
    assert response.status_code == 200, response.json()
    saved = response.json()
    assert {row["id"] for row in saved["accepted"]} == bulk_ids and not saved["skipped"]
    for row in saved["accepted"]:
        assert wait_for_task(client, row["task"])["rag_indexed"]

    corrected = 0
    for row in individual["items"]:
        chosen = truth[row["external_id"]]
        changed = chosen != row["machine_label"]
        corrected += changed
        response = client.post(f"/api/records/{row['id']}/review", json={
            "label": chosen,
            "reviewer": reviewer,
            "note": "测试回填使用样本清单中的已知标签。" if changed else "",
        })
        assert response.status_code == 200, response.json()
        result = wait_for_task(client, response.json()["result"]["task"])
        assert result["rag_indexed"]

    rows = export_batch(client, batch_id)
    lookup = {row["external_id"]: row for row in rows}
    assert len(rows) == len(lookup) == len(input_rows)
    bulk_assets = {row["external_id"] for row in bulk["items"]}
    bulk_audit_ids = set()
    for asset in input_rows:
        row = lookup[asset["external_id"]]
        assert row["final_label"] == truth[asset["external_id"]]
        assert row["reviewer"] == reviewer
        history = json.loads(row["review_history"])
        assert row["reviewed_at"] and row["prompt_version"] and len(history) == 1
        details = history[0]["details"]
        assert (details.get("method") == "bulk") == (row["external_id"] in bulk_assets)
        if row["external_id"] in bulk_assets:
            assert details["bulk_review_id"] and details["policy_references"]
            bulk_audit_ids.add(details["bulk_review_id"])
        if row["review_action"] == "corrected":
            assert row["review_note"]
    assert len(bulk_audit_ids) == 1
    citations = sum(bool(json.loads(row["policy_references"])) for row in rows)
    assert citations
    print("Round trip:", {
        "imported": len(input_rows), "bulk": len(bulk_ids), "individual": len(individual_ids),
        "corrected": corrected, "citations": citations, "filled": len(lookup),
    }, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "examples" / "manual_20261116")
    parser.add_argument("--bge-url", default="http://127.0.0.1:4182")
    parser.add_argument("--jev-url", default="http://127.0.0.1:8017")
    args = parser.parse_args()

    # Only the embedding and prediction APIs are used. Keep all writes local to the temp directory.
    for key in ("TAGLOOP_BGE_URL", "TAGLOOP_BM25_URL", "TAGLOOP_MILVUS_URL"):
        os.environ.pop(key, None)
    bge = HTTPBGEAdapter(args.bge_url)
    if not bge.health():
        raise RuntimeError(f"测试需要已运行的 BGE 服务：{args.bge_url}")
    jev = RunningJevEngine(base_url=args.jev_url)
    jev.ensure_ready()
    manifest = json.loads((args.run_dir / "manifest.json").read_text(encoding="utf-8"))
    documents = json.loads((args.run_dir / "knowledge_docs.json").read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory(prefix="tagloop-pilot-") as folder:
        root = Path(folder)
        store = TagStore(root / "pilot.sqlite3", root / "model.joblib")
        rag = RAGKnowledgeService(store.db_path, bge.embed_texts)
        for document in documents:
            rag.add_document(**document)
        learner = NeuralKnowledgeLearner(
            root / "neural_adapters", bge.embed_texts, encoder_id="bge-base-zh-768"
        )
        app = create_app(store, jev_engine=jev, neural_learner=learner, rag_service=rag)
        with TestClient(app) as client:
            check_round_trip(client, args.run_dir, manifest["knowledge_base"])


if __name__ == "__main__":
    main()
