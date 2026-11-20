"""Synthetic benchmark for local, BM25, and optional Milvus retrieval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time
import uuid

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.retrieval import (
    HTTPBM25Backend,
    HTTPDenseBackend,
    SQLiteVectorBackend,
)


TOPICS = [
    "客户手机号和收货地址",
    "员工薪资与绩效",
    "身份证号和银行卡号",
    "内部经营预算",
    "合同付款节点",
    "系统密钥和访问令牌",
    "医疗诊断和完整病历",
    "公开商品价格",
]


def percentile(values: list[float], ratio: float) -> float:
    ordered = sorted(values)
    index = int((len(ordered) - 1) * ratio)
    return ordered[index]


def build_dataset(count: int, dimension: int, knowledge_base: str):
    rng = np.random.default_rng(42)
    vectors = rng.normal(size=(count, dimension)).astype("float32")
    vectors /= np.clip(
        np.linalg.norm(vectors, axis=1, keepdims=True),
        1e-9,
        None,
    )
    items = []
    for index in range(count):
        topic = TOPICS[index % len(TOPICS)]
        items.append(
            {
                "reference_type": "benchmark",
                "reference_id": f"bench-{index}",
                "knowledge_base": knowledge_base,
                "kind": "case" if index % 3 else "policy",
                "chunk_index": 0,
                "text": (
                    f"{topic}，数据字段 field_{index:07d}，"
                    f"记录编号 item_{index:07d}。"
                ),
                "metadata": {
                    "title": f"测试知识 {index}",
                    "source": "synthetic-benchmark",
                },
                "vector": vectors[index],
                "dimension": dimension,
                "encoder_id": f"benchmark-{dimension}",
                "created_at": "",
            }
        )
    return items, vectors


def latency_summary(timings_ms: list[float]) -> dict:
    return {
        "count": len(timings_ms),
        "mean_ms": round(statistics.mean(timings_ms), 3),
        "p50_ms": round(percentile(timings_ms, 0.50), 3),
        "p95_ms": round(percentile(timings_ms, 0.95), 3),
        "max_ms": round(max(timings_ms), 3),
    }


def run_queries(query_vectors, query_texts, callback) -> dict:
    timings = []
    result_counts = []
    for vector, text in zip(query_vectors, query_texts):
        started = time.perf_counter()
        result = callback(vector, text)
        timings.append((time.perf_counter() - started) * 1000)
        result_counts.append(len(result))
    summary = latency_summary(timings)
    summary["average_results"] = round(
        statistics.mean(result_counts),
        2,
    )
    return summary


def benchmark_local(items, vectors, query_count: int) -> dict:
    with tempfile.TemporaryDirectory() as temp:
        backend = SQLiteVectorBackend(Path(temp) / "benchmark.sqlite3")
        started = time.perf_counter()
        backend.upsert(items)
        index_seconds = time.perf_counter() - started
        query_vectors = vectors[:query_count]
        query_texts = [item["text"] for item in items[:query_count]]
        latency = run_queries(
            query_vectors,
            query_texts,
            lambda vector, text: backend.search(
                vector,
                knowledge_base=items[0]["knowledge_base"],
                encoder_id=items[0]["encoder_id"],
                limit=10,
            ),
        )
        latency["index_seconds"] = round(index_seconds, 3)
        return latency


def benchmark_bm25(
    items,
    query_count: int,
    base_url: str,
) -> dict | None:
    backend = HTTPBM25Backend(base_url, timeout=30)
    if backend.health() is None:
        return None
    started = time.perf_counter()
    backend.upsert(items)
    index_seconds = time.perf_counter() - started
    query_texts = [item["text"] for item in items[:query_count]]
    try:
        latency = run_queries(
            [None] * query_count,
            query_texts,
            lambda vector, text: backend.search_bm25(
                text,
                knowledge_base=items[0]["knowledge_base"],
                encoder_id=items[0]["encoder_id"],
                limit=10,
            ),
        )
        latency["index_seconds"] = round(index_seconds, 3)
        return latency
    finally:
        backend.clear_knowledge_base(items[0]["knowledge_base"])


def benchmark_milvus(
    items,
    vectors,
    query_count: int,
    base_url: str,
) -> dict | None:
    backend = HTTPDenseBackend(base_url, timeout=60)
    if backend.health() is None:
        return None
    started = time.perf_counter()
    backend.upsert(items)
    index_seconds = time.perf_counter() - started
    query_vectors = vectors[:query_count]
    query_texts = [item["text"] for item in items[:query_count]]
    try:
        latency = run_queries(
            query_vectors,
            query_texts,
            lambda vector, text: backend.search(
                vector,
                knowledge_base=items[0]["knowledge_base"],
                encoder_id=items[0]["encoder_id"],
                limit=10,
            ),
        )
        latency["index_seconds"] = round(index_seconds, 3)
        return latency
    finally:
        backend.clear_knowledge_base(items[0]["knowledge_base"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--documents", type=int, default=1000)
    parser.add_argument("--queries", type=int, default=50)
    parser.add_argument("--dimension", type=int, default=768)
    parser.add_argument("--bm25-url", default="http://127.0.0.1:4180")
    parser.add_argument("--milvus-url", default="")
    args = parser.parse_args()
    count = max(1, args.documents)
    query_count = max(1, min(args.queries, count))
    knowledge_base = f"__benchmark_{uuid.uuid4().hex[:8]}"
    items, vectors = build_dataset(
        count,
        max(8, args.dimension),
        knowledge_base,
    )
    report = {
        "documents": count,
        "queries": query_count,
        "dimension": args.dimension,
        "knowledge_base": knowledge_base,
        "local_sqlite": benchmark_local(
            items,
            vectors,
            query_count,
        ),
        "remote_bm25": benchmark_bm25(
            items,
            query_count,
            args.bm25_url,
        )
        if args.bm25_url
        else None,
        "remote_milvus": benchmark_milvus(
            items,
            vectors,
            query_count,
            args.milvus_url,
        )
        if args.milvus_url
        else None,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
