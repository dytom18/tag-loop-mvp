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
        task = client.get(f"/api/tasks/{task['id']}").get_json()["task"]
        if task["status"] == "completed":
            return task["result"]
        if task["status"] == "failed":
            raise RuntimeError(task)
        time.sleep(0.1)
    raise TimeoutError(task)


def import_batch(client, source, knowledge_base):
    response = client.post("/api/batches", data={
        "file": (io.BytesIO(source), "spot_check_20.csv"),
        "knowledge_base": knowledge_base,
    })
    assert response.status_code == 202, response.get_json()
    return response.get_json()


def export_batch(client, batch_id):
    response = client.get(f"/api/batches/{batch_id}/export.csv")
    assert response.status_code == 200, response.get_json()
    return list(csv.DictReader(io.StringIO(response.data.decode("utf-8-sig"))))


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

    query = client.get(f"/api/records?batch_id={batch_id}&page_size=100").get_json()
    assert query["total"] == len(input_rows) == len(query["items"])
    corrected = 0
    for row in query["items"]:
        chosen = truth[row["external_id"]]
        changed = chosen != row["machine_label"]
        corrected += changed
        response = client.post(f"/api/records/{row['id']}/review", json={
            "label": chosen,
            "reviewer": "试点流程验证",
            "note": "测试回填使用样本清单中的已知标签。" if changed else "",
        })
        assert response.status_code == 200, response.get_json()
        result = wait_for_task(client, response.get_json()["result"]["task"])
        assert result["rag_indexed"]

    rows = export_batch(client, batch_id)
    lookup = {row["external_id"]: row for row in rows}
    assert len(rows) == len(lookup) == len(input_rows)
    for asset in input_rows:
        row = lookup[asset["external_id"]]
        assert row["final_label"] == truth[asset["external_id"]]
        assert row["reviewer"] == "试点流程验证"
        assert row["reviewed_at"] and row["prompt_version"] and json.loads(row["review_history"])
        if row["review_action"] == "corrected":
            assert row["review_note"]
    citations = sum(bool(json.loads(row["policy_references"])) for row in rows)
    assert citations
    print("Round trip:", {
        "imported": len(input_rows), "corrected": corrected, "citations": citations, "filled": len(lookup),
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
        check_round_trip(app.test_client(), args.run_dir, manifest["knowledge_base"])


if __name__ == "__main__":
    main()
