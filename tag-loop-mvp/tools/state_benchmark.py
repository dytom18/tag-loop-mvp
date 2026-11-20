"""Measure state and review endpoints using a temporary database and test doubles."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sqlite3
from statistics import median, quantiles
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.app import TagStore, create_app


class TimedConnection(sqlite3.Connection):
    aggregate_ms: list[float]

    def execute(self, sql, *args):
        tracks_stats = ("FROM records" in sql or "FROM record_stats" in sql) and (
            "SUM(" in sql or "GROUP BY" in sql
        )
        if not tracks_stats:
            return super().execute(sql, *args)

        start = time.perf_counter_ns()
        cursor = super().execute(sql, *args)
        self.aggregate_ms.append((time.perf_counter_ns() - start) / 1e6)
        return cursor


class TimedTagStore(TagStore):
    def __init__(self, folder: Path):
        self.aggregate_ms: list[float] = []
        super().__init__(folder / "benchmark.sqlite3", folder / "model.joblib")

    def connect(self):
        connection = sqlite3.connect(self.db_path, timeout=30, factory=TimedConnection)
        connection.row_factory = sqlite3.Row
        connection.aggregate_ms = self.aggregate_ms
        return connection


def percentiles(samples):
    p95 = quantiles(samples, n=20)[18] if len(samples) > 1 else samples[0]
    return [round(median(samples), 3), round(p95, 3)]


def wait_for_review(client, task):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        task = client.get(f"/api/tasks/{task['id']}").get_json()["task"]
        if task["status"] == "completed":
            return
        if task["status"] == "failed":
            raise RuntimeError(task)
        time.sleep(0.002)
    raise TimeoutError(task)


def benchmark(client, store, count):
    with store.database() as connection:
        review_ids = [
            row["id"]
            for row in connection.execute(
                "SELECT id FROM records WHERE split = 'review' ORDER BY id LIMIT 110"
            ).fetchall()
        ]
    for endpoint, targets in (("state", range(110)), ("review", review_ids)):
        if not targets:
            continue
        wall_ms = []
        aggregate_ms = []
        warmup = min(10, len(targets) - 1)
        for index, record_id in enumerate(targets):
            store.aggregate_ms.clear()
            started = time.perf_counter_ns()
            if endpoint == "state":
                response = client.get("/api/state")
            else:
                response = client.post(
                    f"/api/records/{record_id}/review", json={"label": "L1 公开"}
                )
            elapsed = (time.perf_counter_ns() - started) / 1e6
            assert response.status_code == 200, response.get_json()
            if index >= warmup:
                wall_ms.append(elapsed)
                aggregate_ms.append(sum(store.aggregate_ms))
            if endpoint == "review":
                wait_for_review(client, response.get_json()["result"]["task"])
        print(json.dumps({
            "rows": count,
            "endpoint": endpoint,
            "total_ms": percentiles(wall_ms),
            "aggregate_ms": percentiles(aggregate_ms),
        }), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "examples" / "manual_20261116")
    args = parser.parse_args()

    # The benchmark's test doubles do not require any running service.
    os.environ.pop("TAGLOOP_BGE_URL", None)
    sys.path.insert(0, str(ROOT / "tests"))
    from test_app import FakeEntityExtractor, FakeJevEngine, FakeNeuralLearner, FakeRAGService

    rows = []
    for filename, split in (("review.csv", "review"), ("training.csv", "labeled")):
        with (args.run_dir / filename).open(encoding="utf-8-sig", newline="") as file:
            rows.extend(
                (row["text"], split, "manual-sample", row["source"])
                for row in csv.DictReader(file)
            )

    for copies in (1, 20):
        with tempfile.TemporaryDirectory(prefix="tagloop-benchmark-") as folder:
            store = TimedTagStore(Path(folder))
            with store.database() as connection:
                connection.executemany(
                    """
                    INSERT INTO records(text, split, knowledge_base, source, created_at)
                    VALUES (?, ?, ?, ?, 'benchmark')
                    """,
                    rows * copies,
                )
            app = create_app(
                store,
                jev_engine=FakeJevEngine(),
                entity_extractor=FakeEntityExtractor(),
                neural_learner=FakeNeuralLearner(),
                rag_service=FakeRAGService(),
            )
            benchmark(app.test_client(), store, len(rows) * copies)


if __name__ == "__main__":
    main()
