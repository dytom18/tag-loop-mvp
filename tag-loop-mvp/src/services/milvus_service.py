"""Standalone Milvus dense retrieval service for the FastAPI application."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import threading

from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn


class SearchRequest(BaseModel):
    vector: list[float]
    knowledge_base: str = "默认知识库"
    encoder_id: str = "bge-base-zh-768"
    kinds: list[str] | None = None
    limit: int = 20


class DeleteRequest(BaseModel):
    reference_type: str
    reference_id: str


class MilvusIndex:
    def __init__(
        self,
        uri: str,
        collection: str,
        dimension: int = 768,
    ):
        self.uri = uri
        self.collection = collection
        self.dimension = dimension
        self.lock = threading.RLock()
        self.client = None
        self.error: str | None = None
        self._connect()

    def _connect(self) -> None:
        try:
            from pymilvus import MilvusClient

            uri = self.uri
            if not uri.startswith(("http://", "https://", "tcp://")):
                path = Path(uri)
                if path.suffix:
                    uri = os.path.relpath(path, Path.cwd()).replace("\\", "/")
                    if not uri.startswith("./"):
                        uri = f"./{uri}"
            self.client = MilvusClient(uri=uri)
            self._ensure_collection()
            self.error = None
        except Exception as exc:
            self.client = None
            self.error = str(exc)

    def _ensure_collection(self) -> None:
        if self.client.has_collection(self.collection):
            self.client.load_collection(self.collection)
            return
        self.client.create_collection(
            collection_name=self.collection,
            dimension=self.dimension,
            primary_field_name="id",
            id_type="string",
            vector_field_name="vector",
            metric_type="COSINE",
            auto_id=False,
            enable_dynamic_field=True,
        )
        self.client.load_collection(self.collection)

    def _require_client(self):
        if self.client is None:
            raise RuntimeError(self.error or "Milvus unavailable")
        return self.client

    @staticmethod
    def _item_id(item: dict) -> str:
        raw = (
            f"{item['reference_type']}|{item['reference_id']}|"
            f"{int(item.get('chunk_index', 0))}"
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def _escape(value: str) -> str:
        return str(value).replace("\\", "\\\\").replace('"', '\\"')

    def upsert(self, items: list[dict]) -> int:
        if not items:
            return 0
        client = self._require_client()
        rows = []
        for item in items:
            vector = list(item["vector"])
            if len(vector) != self.dimension:
                raise ValueError(
                    f"Milvus dimension mismatch: {len(vector)} != {self.dimension}"
                )
            rows.append(
                {
                    "id": self._item_id(item),
                    "vector": vector,
                    "reference_type": item["reference_type"],
                    "reference_id": str(item["reference_id"]),
                    "knowledge_base": item["knowledge_base"],
                    "kind": item["kind"],
                    "chunk_index": int(item.get("chunk_index", 0)),
                    "text": item["text"],
                    "metadata_json": json.dumps(
                        item.get("metadata", {}),
                        ensure_ascii=False,
                    ),
                    "encoder_id": item["encoder_id"],
                }
            )
        with self.lock:
            client.upsert(self.collection, rows)
        return len(rows)

    def delete_reference(self, reference_type: str, reference_id: str) -> None:
        client = self._require_client()
        expression = (
            f'reference_type == "{self._escape(reference_type)}" and '
            f'reference_id == "{self._escape(str(reference_id))}"'
        )
        with self.lock:
            client.delete(self.collection, filter=expression)

    def search(self, request: SearchRequest) -> list[dict]:
        client = self._require_client()
        filters = [
            f'knowledge_base == "{self._escape(request.knowledge_base)}"',
            f'encoder_id == "{self._escape(request.encoder_id)}"',
        ]
        if request.kinds:
            values = ",".join(
                f'"{self._escape(kind)}"' for kind in request.kinds
            )
            filters.append(f"kind in [{values}]")
        hits = client.search(
            collection_name=self.collection,
            data=[list(request.vector)],
            anns_field="vector",
            search_params={
                "metric_type": "COSINE",
                "params": {"ef": 64},
            },
            limit=max(1, min(request.limit, 100)),
            filter=" and ".join(filters),
            output_fields=[
                "reference_type",
                "reference_id",
                "knowledge_base",
                "kind",
                "chunk_index",
                "text",
                "metadata_json",
                "encoder_id",
            ],
        )
        rows = []
        for hit in hits[0]:
            entity = hit.get("entity", {})
            rows.append(
                {
                    **entity,
                    "metadata": json.loads(
                        entity.get("metadata_json") or "{}"
                    ),
                    "vector_score": float(hit.get("distance", 0.0)),
                }
            )
        return rows

    def status(self) -> dict:
        if self.client is None:
            return {
                "status": "error",
                "backend": "Milvus",
                "uri": self.uri,
                "collection": self.collection,
                "error": self.error,
            }
        try:
            stats = self.client.get_collection_stats(self.collection)
            return {
                "status": "ok",
                "backend": "Milvus",
                "uri": self.uri,
                "collection": self.collection,
                "dimension": self.dimension,
                "row_count": stats.get("row_count", 0),
            }
        except Exception as exc:
            return {
                "status": "error",
                "backend": "Milvus",
                "error": str(exc),
            }

    def reset(self) -> None:
        client = self._require_client()
        with self.lock:
            if client.has_collection(self.collection):
                client.drop_collection(self.collection)
            self._ensure_collection()

    def clear_knowledge_base(self, knowledge_base: str) -> None:
        client = self._require_client()
        expression = (
            f'knowledge_base == "{self._escape(knowledge_base)}"'
        )
        with self.lock:
            client.delete(self.collection, filter=expression)


def create_app(
    uri: str | None = None,
    collection: str | None = None,
    dimension: int | None = None,
) -> FastAPI:
    index = MilvusIndex(
        uri or os.getenv("MILVUS_URI", "http://127.0.0.1:19530"),
        collection or os.getenv("TAGLOOP_MILVUS_COLLECTION", "tagloop_vectors"),
        dimension or int(os.getenv("TAGLOOP_MILVUS_DIM", "768")),
    )
    app = FastAPI(title="Tag Loop Milvus")

    @app.get("/health")
    def health():
        return index.status()

    @app.post("/upsert")
    def upsert(payload: dict):
        return {"upserted": index.upsert(payload.get("items") or [])}

    @app.post("/delete")
    def delete(request: DeleteRequest):
        index.delete_reference(request.reference_type, request.reference_id)
        return {"deleted": True}

    @app.post("/search")
    def search(request: SearchRequest):
        return {"result": index.search(request)}

    @app.post("/reset")
    def reset():
        index.reset()
        return {"reset": True}

    @app.post("/clear-knowledge-base")
    def clear_knowledge_base(payload: dict):
        index.clear_knowledge_base(payload.get("knowledge_base", ""))
        return {"cleared": True}

    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=4181)
    parser.add_argument("--uri", default=None)
    parser.add_argument("--collection", default=None)
    parser.add_argument("--dimension", type=int, default=None)
    args = parser.parse_args()
    uvicorn.run(
        create_app(
            uri=args.uri,
            collection=args.collection,
            dimension=args.dimension,
        ),
        host=args.host,
        port=args.port,
    )


if __name__ == "__main__":
    main()
