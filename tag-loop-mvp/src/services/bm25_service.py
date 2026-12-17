"""Standalone SQLite FTS5 BM25 service for hybrid RAG retrieval."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
import threading

from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

from ..retrieval import fts_match_query, lexical_text


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = ROOT / "data" / "bm25_service.sqlite3"


class SearchRequest(BaseModel):
    query: str
    knowledge_base: str = "默认知识库"
    encoder_id: str | None = "bge-base-zh-768"
    kinds: list[str] | None = None
    limit: int = 20


class DeleteRequest(BaseModel):
    reference_type: str
    reference_id: str


class BM25Index:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.lock = threading.RLock()
        self._initialize()

    @contextmanager
    def database(self):
        connection = sqlite3.connect(self.db_path, timeout=30)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self.database() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS bm25_documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    reference_type TEXT NOT NULL,
                    reference_id TEXT NOT NULL,
                    knowledge_base TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    lexical_text TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    encoder_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(reference_type, reference_id, chunk_index)
                )
                """
            )
            connection.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS bm25_documents_fts
                USING fts5(
                    lexical_text,
                    content='bm25_documents',
                    content_rowid='id',
                    tokenize='unicode61 remove_diacritics 0'
                )
                """
            )
            connection.execute(
                """
                CREATE TRIGGER IF NOT EXISTS bm25_documents_ai
                AFTER INSERT ON bm25_documents BEGIN
                    INSERT INTO bm25_documents_fts(rowid, lexical_text)
                    VALUES (new.id, new.lexical_text);
                END
                """
            )
            connection.execute(
                """
                CREATE TRIGGER IF NOT EXISTS bm25_documents_ad
                AFTER DELETE ON bm25_documents BEGIN
                    INSERT INTO bm25_documents_fts(
                        bm25_documents_fts, rowid, lexical_text
                    )
                    VALUES ('delete', old.id, old.lexical_text);
                END
                """
            )
            connection.execute(
                """
                CREATE TRIGGER IF NOT EXISTS bm25_documents_au
                AFTER UPDATE ON bm25_documents BEGIN
                    INSERT INTO bm25_documents_fts(
                        bm25_documents_fts, rowid, lexical_text
                    )
                    VALUES ('delete', old.id, old.lexical_text);
                    INSERT INTO bm25_documents_fts(rowid, lexical_text)
                    VALUES (new.id, new.lexical_text);
                END
                """
            )
            connection.execute(
                "INSERT INTO bm25_documents_fts(bm25_documents_fts) VALUES('rebuild')"
            )

    def upsert(self, items: list[dict]) -> int:
        with self.lock, self.database() as connection:
            for item in items:
                connection.execute(
                    """
                    INSERT INTO bm25_documents(
                        reference_type, reference_id, knowledge_base, kind,
                        chunk_index, text, lexical_text, metadata_json,
                        encoder_id, created_at
                    )
                    VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(reference_type, reference_id, chunk_index)
                    DO UPDATE SET
                        knowledge_base = excluded.knowledge_base,
                        kind = excluded.kind,
                        text = excluded.text,
                        lexical_text = excluded.lexical_text,
                        metadata_json = excluded.metadata_json,
                        encoder_id = excluded.encoder_id,
                        created_at = excluded.created_at
                    """,
                    (
                        item["reference_type"],
                        str(item["reference_id"]),
                        item["knowledge_base"],
                        item["kind"],
                        int(item.get("chunk_index", 0)),
                        item["text"],
                        lexical_text(item["text"]),
                        json.dumps(
                            item.get("metadata", {}),
                            ensure_ascii=False,
                        ),
                        item["encoder_id"],
                        item.get("created_at", ""),
                    ),
                )
        return len(items)

    def delete_reference(self, reference_type: str, reference_id: str) -> None:
        with self.lock, self.database() as connection:
            connection.execute(
                """
                DELETE FROM bm25_documents
                WHERE reference_type = ? AND reference_id = ?
                """,
                (reference_type, str(reference_id)),
            )

    def search(self, request: SearchRequest) -> list[dict]:
        match = fts_match_query(request.query)
        if not match:
            return []
        sql = """
            SELECT d.*, bm25(bm25_documents_fts) AS bm25_score
            FROM bm25_documents_fts
            JOIN bm25_documents d ON d.id = bm25_documents_fts.rowid
            WHERE bm25_documents_fts MATCH ?
              AND d.knowledge_base = ?
        """
        params: list[object] = [
            match,
            request.knowledge_base,
        ]
        if request.encoder_id is not None:
            sql += " AND d.encoder_id = ?"
            params.append(request.encoder_id)
        if request.kinds:
            placeholders = ",".join("?" for _ in request.kinds)
            sql += f" AND d.kind IN ({placeholders})"
            params.extend(request.kinds)
        sql += " ORDER BY bm25_score ASC LIMIT ?"
        params.append(max(1, min(request.limit, 100)))
        with self.lock, self.database() as connection:
            rows = connection.execute(sql, params).fetchall()
        return [
            {
                "reference_type": row["reference_type"],
                "reference_id": row["reference_id"],
                "knowledge_base": row["knowledge_base"],
                "kind": row["kind"],
                "chunk_index": row["chunk_index"],
                "text": row["text"],
                "metadata": json.loads(row["metadata_json"] or "{}"),
                "bm25_score": float(row["bm25_score"]),
            }
            for row in rows
        ]

    def status(self) -> dict:
        with self.database() as connection:
            count = connection.execute(
                "SELECT COUNT(*) FROM bm25_documents"
            ).fetchone()[0]
        return {
            "status": "ok",
            "backend": "SQLite FTS5 BM25",
            "documents": count,
            "tokenizer": "jieba search + Chinese bigram + unicode61",
        }

    def reset(self) -> None:
        with self.lock, self.database() as connection:
            connection.execute("DELETE FROM bm25_documents")

    def clear_knowledge_base(self, knowledge_base: str) -> None:
        with self.lock, self.database() as connection:
            connection.execute(
                "DELETE FROM bm25_documents WHERE knowledge_base = ?",
                (knowledge_base,),
            )


def create_app(db_path: Path = DEFAULT_DB) -> FastAPI:
    index = BM25Index(db_path)
    app = FastAPI(title="Tag Loop BM25")

    @app.get("/health")
    def health():
        return index.status()

    @app.post("/upsert")
    def upsert(payload: dict):
        items = payload.get("items") or []
        return {"upserted": index.upsert(items)}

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
    parser.add_argument("--port", type=int, default=4180)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    args = parser.parse_args()
    uvicorn.run(create_app(args.db), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
