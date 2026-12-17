"""RAG knowledge ingestion and a replaceable hybrid vector retrieval layer."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import threading
import urllib.error
import urllib.request

import jieba
import numpy as np


_EFFECTIVE_POLICY = """
    status = 'active'
    AND (effective_date IS NULL OR effective_date = '' OR effective_date <= date('now', 'localtime'))
"""
_CURRENT_POLICY_INDEX_ROW = f"""
    AND (v.kind != 'policy' OR EXISTS (
        SELECT 1 FROM knowledge_documents AS d
        WHERE d.id = CAST(v.reference_id AS INTEGER) AND d.knowledge_base = v.knowledge_base
          AND {_EFFECTIVE_POLICY}
          AND d.version = json_extract(v.metadata_json, '$.version')
          AND instr(replace(replace(d.content, char(13) || char(10), char(10)), char(13), char(10)), v.text) > 0
    ))
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _blob(vector: np.ndarray) -> bytes:
    return np.asarray(vector, dtype="<f4").tobytes()


def _vector(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype="<f4")


def lexical_tokens(value: str) -> list[str]:
    """Create jieba words plus Chinese bigrams and ASCII identifiers."""
    clean = re.sub(r"\s+", "", str(value or "").lower())
    terms = []
    for segment in re.findall(r"[\u3400-\u9fff]+|[a-z0-9_]+", clean):
        if re.fullmatch(r"[\u3400-\u9fff]+", segment):
            words = [
                word.strip()
                for word in jieba.cut_for_search(segment)
                if word.strip()
                and re.fullmatch(r"[\u3400-\u9fff]+", word.strip())
            ]
            terms.extend(words)
            if len(segment) == 1:
                terms.append(segment)
            else:
                terms.extend(
                    segment[index : index + 2]
                    for index in range(len(segment) - 1)
                )
        elif len(segment) >= 2:
            terms.append(segment)
    return list(dict.fromkeys(terms))


def lexical_text(value: str) -> str:
    return " ".join(lexical_tokens(value))


def fts_match_query(value: str) -> str:
    terms = lexical_tokens(value)[:32]
    return " OR ".join(f'"{term}"' for term in terms)


def split_knowledge_text(
    text: str,
    max_chars: int = 900,
    overlap: int = 120,
) -> list[str]:
    clean = re.sub(r"\r\n?", "\n", str(text or "")).strip()
    if not clean:
        return []
    if len(clean) <= max_chars:
        return [clean]
    chunks = []
    start = 0
    while start < len(clean):
        hard_end = min(len(clean), start + max_chars)
        end = hard_end
        if hard_end < len(clean):
            floor = start + int(max_chars * 0.6)
            boundaries = [
                clean.rfind(mark, floor, hard_end)
                for mark in ("\n", "。", "！", "？", "；")
            ]
            best = max(boundaries)
            if best >= floor:
                end = best + 1
        chunk = clean[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(clean):
            break
        start = max(end - overlap, start + 1)
    return chunks


@contextmanager
def _sqlite_database(db_path: Path):
    connection = sqlite3.connect(db_path, timeout=30)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()


class SQLiteVectorBackend:
    """Small local vector index with a Milvus-compatible operation boundary."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.lock = threading.RLock()
        self._initialize()

    def database(self):
        return _sqlite_database(self.db_path)

    def _initialize(self) -> None:
        with self.database() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS vector_items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    reference_type TEXT NOT NULL,
                    reference_id TEXT NOT NULL,
                    knowledge_base TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL DEFAULT 0,
                    text TEXT NOT NULL,
                    lexical_text TEXT NOT NULL DEFAULT '',
                    metadata_json TEXT NOT NULL,
                    vector BLOB NOT NULL,
                    dimension INTEGER NOT NULL,
                    encoder_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(reference_type, reference_id, chunk_index)
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_vectors_scope
                ON vector_items(knowledge_base, kind, encoder_id)
                """
            )
            columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(vector_items)"
                ).fetchall()
            }
            if "lexical_text" not in columns:
                connection.execute(
                    "ALTER TABLE vector_items ADD COLUMN lexical_text TEXT NOT NULL DEFAULT ''"
                )
                rows = connection.execute(
                    "SELECT id, text FROM vector_items"
                ).fetchall()
                for row in rows:
                    connection.execute(
                        "UPDATE vector_items SET lexical_text = ? WHERE id = ?",
                        (lexical_text(row["text"]), row["id"]),
                    )
            connection.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS vector_items_fts
                USING fts5(
                    lexical_text,
                    content='vector_items',
                    content_rowid='id',
                    tokenize='unicode61 remove_diacritics 0'
                )
                """
            )
            connection.execute(
                """
                CREATE TRIGGER IF NOT EXISTS vector_items_fts_ai
                AFTER INSERT ON vector_items BEGIN
                    INSERT INTO vector_items_fts(rowid, lexical_text)
                    VALUES (new.id, new.lexical_text);
                END
                """
            )
            connection.execute(
                """
                CREATE TRIGGER IF NOT EXISTS vector_items_fts_ad
                AFTER DELETE ON vector_items BEGIN
                    INSERT INTO vector_items_fts(
                        vector_items_fts, rowid, lexical_text
                    )
                    VALUES ('delete', old.id, old.lexical_text);
                END
                """
            )
            connection.execute(
                """
                CREATE TRIGGER IF NOT EXISTS vector_items_fts_au
                AFTER UPDATE ON vector_items BEGIN
                    INSERT INTO vector_items_fts(
                        vector_items_fts, rowid, lexical_text
                    )
                    VALUES ('delete', old.id, old.lexical_text);
                    INSERT INTO vector_items_fts(rowid, lexical_text)
                    VALUES (new.id, new.lexical_text);
                END
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS vector_fts_meta(
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            version = connection.execute(
                "SELECT value FROM vector_fts_meta WHERE key = 'index_version'"
            ).fetchone()
            if not version or version["value"] != "bm25-jieba-bigram-v2":
                rows = connection.execute(
                    "SELECT id, text FROM vector_items"
                ).fetchall()
                for row in rows:
                    connection.execute(
                        "UPDATE vector_items SET lexical_text = ? WHERE id = ?",
                        (lexical_text(row["text"]), row["id"]),
                    )
                connection.execute(
                    "INSERT INTO vector_items_fts(vector_items_fts) VALUES('rebuild')"
                )
                connection.execute(
                    """
                    INSERT INTO vector_fts_meta(key, value)
                    VALUES('index_version', 'bm25-jieba-bigram-v2')
                    ON CONFLICT(key) DO UPDATE SET value = excluded.value
                    """
                )

    def delete_reference(self, reference_type: str, reference_id: str) -> None:
        with self.lock, self.database() as connection:
            connection.execute(
                "DELETE FROM vector_items WHERE reference_type = ? AND reference_id = ?",
                (reference_type, str(reference_id)),
            )

    def upsert(self, items: list[dict]) -> None:
        if not items:
            return
        created_at = _now()
        with self.lock, self.database() as connection:
            for item in items:
                vector = np.asarray(item["vector"], dtype="float32")
                connection.execute(
                    """
                    INSERT INTO vector_items(
                        reference_type, reference_id, knowledge_base, kind,
                        chunk_index, text, lexical_text, metadata_json, vector,
                        dimension, encoder_id, created_at
                    )
                    VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(reference_type, reference_id, chunk_index)
                    DO UPDATE SET
                        knowledge_base = excluded.knowledge_base,
                        kind = excluded.kind,
                        text = excluded.text,
                        lexical_text = excluded.lexical_text,
                        metadata_json = excluded.metadata_json,
                        vector = excluded.vector,
                        dimension = excluded.dimension,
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
                        _blob(vector),
                        len(vector),
                        item["encoder_id"],
                        created_at,
                    ),
                )

    def search(
        self,
        vector: np.ndarray,
        knowledge_base: str,
        encoder_id: str,
        kinds: list[str] | None = None,
        limit: int = 20,
        *,
        current_policies: bool = False,
    ) -> list[dict]:
        query = np.asarray(vector, dtype="float32")
        dimension = len(query)
        sql = """
            SELECT v.* FROM vector_items AS v
            WHERE knowledge_base = ?
              AND encoder_id = ?
              AND dimension = ?
        """
        params: list[object] = [knowledge_base, encoder_id, dimension]
        if kinds:
            placeholders = ",".join("?" for _ in kinds)
            sql += f" AND kind IN ({placeholders})"
            params.extend(kinds)
        if current_policies:
            sql += _CURRENT_POLICY_INDEX_ROW
        with self.lock, self.database() as connection:
            rows = connection.execute(sql, params).fetchall()
        query_norm = float(np.linalg.norm(query))
        if query_norm:
            query = query / query_norm
        scored = []
        for row in rows:
            candidate = _vector(row["vector"])
            norm = float(np.linalg.norm(candidate))
            if norm:
                candidate = candidate / norm
            score = float(np.dot(query, candidate))
            scored.append(
                {
                    "reference_type": row["reference_type"],
                    "reference_id": row["reference_id"],
                    "knowledge_base": row["knowledge_base"],
                    "kind": row["kind"],
                    "chunk_index": row["chunk_index"],
                    "text": row["text"],
                    "metadata": json.loads(row["metadata_json"] or "{}"),
                    "vector_score": score,
                }
            )
        scored.sort(key=lambda item: item["vector_score"], reverse=True)
        return scored[: max(1, limit)]

    def search_bm25(
        self,
        query: str,
        knowledge_base: str,
        encoder_id: str | None,
        kinds: list[str] | None = None,
        limit: int = 20,
        *,
        current_policies: bool = False,
    ) -> list[dict]:
        match = fts_match_query(query)
        if not match:
            return []
        sql = """
            SELECT v.*, bm25(vector_items_fts) AS bm25_score
            FROM vector_items_fts
            JOIN vector_items v ON v.id = vector_items_fts.rowid
            WHERE vector_items_fts MATCH ?
              AND v.knowledge_base = ?
        """
        params: list[object] = [match, knowledge_base]
        if encoder_id is not None:
            sql += " AND v.encoder_id = ?"
            params.append(encoder_id)
        if kinds:
            placeholders = ",".join("?" for _ in kinds)
            sql += f" AND v.kind IN ({placeholders})"
            params.extend(kinds)
        if current_policies:
            sql += _CURRENT_POLICY_INDEX_ROW
        sql += " ORDER BY bm25_score ASC LIMIT ?"
        params.append(max(1, limit))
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
            rows = connection.execute(
                """
                SELECT knowledge_base, kind, COUNT(*) AS count
                FROM vector_items
                GROUP BY knowledge_base, kind
                """
            ).fetchall()
        by_kind = Counter()
        by_base = Counter()
        for row in rows:
            by_kind[row["kind"]] += row["count"]
            by_base[row["knowledge_base"]] += row["count"]
        return {
            "total": sum(by_kind.values()),
            "by_kind": dict(by_kind),
            "by_knowledge_base": dict(by_base),
        }

    def all_items(self) -> list[dict]:
        with self.lock, self.database() as connection:
            rows = connection.execute(
                "SELECT * FROM vector_items ORDER BY id"
            ).fetchall()
        return [
            {
                "reference_type": row["reference_type"],
                "reference_id": row["reference_id"],
                "knowledge_base": row["knowledge_base"],
                "kind": row["kind"],
                "chunk_index": row["chunk_index"],
                "text": row["text"],
                "metadata": json.loads(row["metadata_json"] or "{}"),
                "vector": _vector(row["vector"]),
                "dimension": row["dimension"],
                "encoder_id": row["encoder_id"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def reset(self) -> None:
        with self.lock, self.database() as connection:
            connection.execute("DELETE FROM vector_items")


class _HTTPRetrievalBackend:
    def __init__(self, base_url: str, timeout: float):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, path: str, payload: dict | None = None) -> dict:
        data = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers=headers,
            method="POST" if payload is not None else "GET",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def delete_reference(self, reference_type: str, reference_id: str) -> None:
        self._request(
            "/delete",
            {
                "reference_type": reference_type,
                "reference_id": str(reference_id),
            },
        )

    def status(self) -> dict:
        return self._request("/health")

    def reset(self) -> None:
        self._request("/reset", {})

    def clear_knowledge_base(self, knowledge_base: str) -> None:
        self._request(
            "/clear-knowledge-base",
            {"knowledge_base": knowledge_base},
        )


class HTTPBM25Backend(_HTTPRetrievalBackend):
    """Independent BM25 service client with a local fallback contract."""

    def __init__(self, base_url: str, timeout: float = 5.0):
        super().__init__(base_url, timeout)

    def health(self) -> dict | None:
        try:
            return self._request("/health")
        except Exception:
            return None

    def upsert(self, items: list[dict]) -> None:
        if not items:
            return
        self._request(
            "/upsert",
            {
                "items": [
                    {
                        "reference_type": item["reference_type"],
                        "reference_id": str(item["reference_id"]),
                        "knowledge_base": item["knowledge_base"],
                        "kind": item["kind"],
                        "chunk_index": int(item.get("chunk_index", 0)),
                        "text": item["text"],
                        "metadata": item.get("metadata", {}),
                        "encoder_id": item["encoder_id"],
                        "created_at": item.get("created_at", ""),
                    }
                    for item in items
                ]
            },
        )

    def search_bm25(
        self,
        query: str,
        knowledge_base: str,
        encoder_id: str | None,
        kinds: list[str] | None = None,
        limit: int = 20,
    ) -> list[dict]:
        payload = self._request(
            "/search",
            {
                "query": query,
                "knowledge_base": knowledge_base,
                "encoder_id": encoder_id,
                "kinds": kinds,
                "limit": max(1, limit),
            },
        )
        return payload.get("result", [])


class HTTPDenseBackend(_HTTPRetrievalBackend):
    """Client for an independent Milvus-backed dense retrieval service."""

    def __init__(self, base_url: str, timeout: float = 10.0):
        super().__init__(base_url, timeout)

    def health(self) -> dict | None:
        try:
            payload = self._request("/health")
            return payload if payload.get("status") == "ok" else None
        except Exception:
            return None

    def upsert(self, items: list[dict]) -> None:
        if not items:
            return
        self._request(
            "/upsert",
            {
                "items": [
                    {
                        **{
                            key: value
                            for key, value in item.items()
                            if key != "vector"
                        },
                        "reference_id": str(item["reference_id"]),
                        "vector": np.asarray(
                            item["vector"],
                            dtype="float32",
                        ).tolist(),
                    }
                    for item in items
                ]
            },
        )

    def search(
        self,
        vector: np.ndarray,
        knowledge_base: str,
        encoder_id: str,
        kinds: list[str] | None = None,
        limit: int = 20,
    ) -> list[dict]:
        payload = self._request(
            "/search",
            {
                "vector": np.asarray(vector, dtype="float32").tolist(),
                "knowledge_base": knowledge_base,
                "encoder_id": encoder_id,
                "kinds": kinds,
                "limit": max(1, limit),
            },
        )
        return payload.get("result", [])


class RAGKnowledgeService:
    def __init__(
        self,
        db_path: Path,
        encoder,
        encoder_id: str = "bge-base-zh-768",
        bm25_url: str | None = None,
        dense_url: str | None = None,
    ):
        self.db_path = Path(db_path)
        self.encoder = encoder
        self.encoder_id = encoder_id
        self.backend = SQLiteVectorBackend(self.db_path)
        configured_dense = dense_url if dense_url is not None else os.getenv("TAGLOOP_MILVUS_URL")
        remote_dense = (
            HTTPDenseBackend(configured_dense)
            if configured_dense and self.encoder is not None
            else None
        )
        self.dense_backend = (
            remote_dense
            if remote_dense and remote_dense.health() is not None
            else self.backend
        )
        configured_bm25 = bm25_url if bm25_url is not None else os.getenv("TAGLOOP_BM25_URL")
        remote_bm25 = (
            HTTPBM25Backend(configured_bm25)
            if configured_bm25
            else None
        )
        self.bm25_backend = (
            remote_bm25
            if remote_bm25 and remote_bm25.health() is not None
            else self.backend
        )
        self._initialize_documents()

    def database(self):
        return _sqlite_database(self.db_path)

    def _initialize_documents(self) -> None:
        with self.database() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS knowledge_documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    external_id TEXT NOT NULL UNIQUE,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    source TEXT,
                    knowledge_base TEXT NOT NULL,
                    version TEXT NOT NULL DEFAULT 'v1',
                    suggested_label TEXT,
                    effective_date TEXT,
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    def _embed(self, texts: list[str]) -> np.ndarray:
        if self.encoder is None:
            # Lexical-only pilots store the text and metadata in the same index.
            return np.empty((len(texts), 0), dtype="float32")
        vectors = np.asarray(self.encoder(texts), dtype="float32")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.clip(norms, 1e-9, None)

    def add_document(
        self,
        *,
        title: str,
        content: str,
        knowledge_base: str,
        source: str = "",
        version: str = "v1",
        suggested_label: str | None = None,
        effective_date: str | None = None,
        external_id: str | None = None,
    ) -> dict:
        title = title.strip()
        content = content.strip()
        knowledge_base = knowledge_base.strip() or "默认知识库"
        if not title or not content:
            raise ValueError("知识标题和正文不能为空")
        external_id = (
            external_id.strip()
            if external_id
            else hashlib.sha256(
                f"{knowledge_base}\n{title}\n{content}".encode("utf-8")
            ).hexdigest()[:20]
        )
        chunks = split_knowledge_text(content)
        content_sha256 = hashlib.sha256(content.encode("utf-8")).hexdigest()
        vectors = self._embed(chunks)
        now = _now()
        with self.database() as connection:
            existing = connection.execute(
                "SELECT id, created_at FROM knowledge_documents WHERE external_id = ?",
                (external_id,),
            ).fetchone()
            if existing:
                document_id = existing["id"]
                created_at = existing["created_at"]
                connection.execute(
                    """
                    UPDATE knowledge_documents
                    SET title = ?, content = ?, source = ?,
                        knowledge_base = ?, version = ?,
                        suggested_label = ?, effective_date = ?,
                        status = 'active', updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        title,
                        content,
                        source,
                        knowledge_base,
                        version,
                        suggested_label,
                        effective_date,
                        now,
                        document_id,
                    ),
                )
            else:
                cursor = connection.execute(
                    """
                    INSERT INTO knowledge_documents(
                        external_id, title, content, source, knowledge_base,
                        version, suggested_label, effective_date,
                        status, created_at, updated_at
                    )
                    VALUES(?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)
                    """,
                    (
                        external_id,
                        title,
                        content,
                        source,
                        knowledge_base,
                        version,
                        suggested_label,
                        effective_date,
                        now,
                        now,
                    ),
                )
                document_id = cursor.lastrowid
                created_at = now

        self.backend.delete_reference("document", str(document_id))
        vector_items = [
                {
                    "reference_type": "document",
                    "reference_id": str(document_id),
                    "knowledge_base": knowledge_base,
                    "kind": "policy",
                    "chunk_index": index,
                    "text": chunk,
                    "vector": vector,
                    "metadata": {
                        "document_id": document_id,
                        "external_id": external_id,
                        "title": title,
                        "source": source,
                        "version": version,
                        "content_sha256": content_sha256,
                        "suggested_label": suggested_label,
                        "effective_date": effective_date,
                        "created_at": created_at,
                    },
                    "encoder_id": self.encoder_id,
                }
                for index, (chunk, vector) in enumerate(zip(chunks, vectors))
            ]
        self.backend.upsert(vector_items)
        if self.dense_backend is not self.backend:
            self.dense_backend.delete_reference(
                "document",
                str(document_id),
            )
            self.dense_backend.upsert(vector_items)
        if self.bm25_backend is not self.backend:
            self.bm25_backend.upsert(vector_items)
        return {
            "document_id": document_id,
            "external_id": external_id,
            "title": title,
            "knowledge_base": knowledge_base,
            "version": version,
            "chunks": len(chunks),
            "updated_at": now,
        }

    def index_case(
        self,
        *,
        record_id: int,
        text: str,
        human_label: str,
        knowledge_base: str,
        source: str = "",
    ) -> None:
        vector = self._embed([text])[0]
        self.backend.delete_reference("case", str(record_id))
        vector_items = [
                {
                    "reference_type": "case",
                    "reference_id": str(record_id),
                    "knowledge_base": knowledge_base,
                    "kind": "case",
                    "chunk_index": 0,
                    "text": text,
                    "vector": vector,
                    "metadata": {
                        "record_id": record_id,
                        "human_label": human_label,
                        "source": source,
                    },
                    "encoder_id": self.encoder_id,
                }
            ]
        self.backend.upsert(vector_items)
        if self.dense_backend is not self.backend:
            self.dense_backend.delete_reference("case", str(record_id))
            self.dense_backend.upsert(vector_items)
        if self.bm25_backend is not self.backend:
            self.bm25_backend.upsert(vector_items)

    def _remote_results_current(self, hits: list[dict], knowledge_base: str, kinds: list[str] | None) -> bool:
        if any(item["knowledge_base"] != knowledge_base or (kinds and item["kind"] not in kinds) for item in hits):
            return False
        policy_hits = [item for item in hits if item["kind"] == "policy"]
        if not policy_hits:
            return True
        document_ids = {int(item["reference_id"]) for item in policy_hits}
        with self.database() as connection:
            rows = connection.execute(
                f"""
                SELECT id, version, content FROM knowledge_documents
                WHERE knowledge_base = ? AND {_EFFECTIVE_POLICY}
                  AND id IN (SELECT value FROM json_each(?))
                """,
                (knowledge_base, json.dumps(list(document_ids))),
            ).fetchall()
        documents = {
            row["id"]: (row["version"], row["content"].replace("\r\n", "\n").replace("\r", "\n"),
                        hashlib.sha256(row["content"].encode("utf-8")).hexdigest())
            for row in rows
        }
        for item in policy_hits:
            current = documents.get(int(item["reference_id"]))
            if not current:
                return False
            version, content, digest = current
            metadata = item["metadata"]
            if (metadata.get("version") != version or metadata.get("content_sha256", digest) != digest
                    or not item["text"] or item["text"] not in content):
                return False
        return True

    def _search_index(self, index, method, query, *, knowledge_base, encoder_id, kinds, limit):
        options = dict(knowledge_base=knowledge_base, encoder_id=encoder_id, kinds=kinds, limit=limit)
        if index is not self.backend:
            try:
                hits = getattr(index, method)(query, **options)
                if hits and self._remote_results_current(hits, knowledge_base, kinds):
                    return hits
            except Exception:
                pass  # The local index remains available while a remote mirror is offline.
        return getattr(self.backend, method)(query, **options, current_policies=True)

    def search(
        self,
        query: str,
        knowledge_base: str,
        limit: int = 6,
        kinds: list[str] | None = None,
    ) -> list[dict]:
        if not query.strip():
            return []
        knowledge_base = knowledge_base.strip() or "默认知识库"
        search_limit = max(limit * 4, 20)
        dense = []
        if self.encoder is not None:
            try:
                vector = self._embed([query])[0]
            except Exception:
                # Existing policy/case text remains searchable while BGE is offline.
                vector = None
            if vector is not None:
                dense = self._search_index(
                    self.dense_backend, "search", vector, knowledge_base=knowledge_base,
                    encoder_id=self.encoder_id, kinds=kinds, limit=search_limit,
                )
        lexical = self._search_index(
            self.bm25_backend, "search_bm25", query, knowledge_base=knowledge_base,
            encoder_id=None, kinds=kinds, limit=search_limit,
        )

        merged: dict[tuple, dict] = {}
        for rank, item in enumerate(dense, 1):
            key = (
                item["reference_type"],
                item["reference_id"],
                item["chunk_index"],
            )
            row = merged.setdefault(key, {**item})
            row["vector_rank"] = rank
            row["rrf_score"] = 1.0 / (60 + rank)
        for rank, item in enumerate(lexical, 1):
            key = (
                item["reference_type"],
                item["reference_id"],
                item["chunk_index"],
            )
            row = merged.setdefault(key, {**item})
            row["bm25_rank"] = rank
            row["bm25_score"] = item["bm25_score"]
            row["rrf_score"] = row.get("rrf_score", 0.0) + 1.0 / (60 + rank)

        results = list(merged.values())
        for item in results:
            item["score"] = round(item.pop("rrf_score"), 6)
            item["rerank"] = "RRF(dense, bm25)"
        results.sort(key=lambda item: item["score"], reverse=True)
        return results[: max(1, min(limit, 20))]

    def list_documents(self, knowledge_base: str | None = None) -> list[dict]:
        sql = """
            SELECT id, external_id, title, source, knowledge_base,
                   version, suggested_label, effective_date, status,
                   created_at, updated_at
            FROM knowledge_documents
        """
        params: list[object] = []
        if knowledge_base:
            sql += " WHERE knowledge_base = ?"
            params.append(knowledge_base)
        sql += " ORDER BY id DESC"
        with self.database() as connection:
            rows = connection.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    def delete_document(self, document_id: int) -> None:
        with self.database() as connection:
            row = connection.execute(
                "SELECT id FROM knowledge_documents WHERE id = ?",
                (document_id,),
            ).fetchone()
            if not row:
                raise LookupError("知识文档不存在")
        index_errors = self.delete_reference_everywhere(
            "document",
            str(document_id),
        )
        if index_errors:
            try:
                self.reindex_all()
            except Exception:
                pass
            detail = "；".join(index_errors)
            raise RuntimeError(f"知识文档索引删除失败：{detail}")
        try:
            with self.database() as connection:
                connection.execute(
                    "DELETE FROM knowledge_documents WHERE id = ?",
                    (document_id,),
                )
        except Exception:
            try:
                self.reindex_all()
            except Exception:
                pass
            raise

    def delete_reference_everywhere(
        self,
        reference_type: str,
        reference_id: str,
    ) -> list[str]:
        """Delete a reference from every configured retrieval backend."""
        backends = [
            ("SQLite", self.backend),
            ("Milvus", self.dense_backend),
            ("BM25", self.bm25_backend),
        ]
        seen = set()
        errors = []
        for name, backend in backends:
            backend_id = id(backend)
            if backend_id in seen:
                continue
            seen.add(backend_id)
            try:
                backend.delete_reference(reference_type, reference_id)
            except Exception as exc:
                errors.append(f"{name}: {exc}")
        return errors

    def status(self) -> dict:
        with self.database() as connection:
            knowledge_bases = dict(connection.execute(
                """
                SELECT knowledge_base, COUNT(*)
                FROM knowledge_documents
                WHERE status = 'active'
                GROUP BY knowledge_base
                """
            ).fetchall())
        return {
            "name": "RAG 知识检索",
            "available": True,
            "running": True,
            "documents": sum(knowledge_bases.values()),
            "knowledge_bases": knowledge_bases,
            "vectors": self.backend.status(),
            "encoder_id": self.encoder_id,
            "backend": (
                "Milvus HTTP service"
                if self.dense_backend is not self.backend
                else "SQLite local vector backend" if self.encoder is not None else "Keyword search"
            ),
            "bm25_backend": (
                "remote HTTP service"
                if self.bm25_backend is not self.backend
                else "embedded SQLite FTS5"
            ),
            "fts5": True,
            "bm25_tokenizer": "jieba search + Chinese bigram + unicode61",
            "algorithm": "Dense cosine + SQLite FTS5 BM25 + RRF" if self.encoder is not None else "SQLite FTS5 BM25",
        }

    def sync_remote_indexes(self) -> dict:
        items = self.backend.all_items()
        synced_bm25 = 0
        synced_dense = 0
        if self.bm25_backend is not self.backend and items:
            status = self.bm25_backend.status()
            if int(status.get("documents", 0)) < len(items):
                self.bm25_backend.upsert(items)
                synced_bm25 = len(items)
        if self.dense_backend is not self.backend and items:
            status = self.dense_backend.status()
            if int(status.get("row_count", 0)) < len(items):
                self.dense_backend.upsert(items)
                synced_dense = len(items)
        return {
            "local_items": len(items),
            "synced_bm25": synced_bm25,
            "synced_dense": synced_dense,
        }

    def reindex_all(self) -> dict:
        with self.database() as connection:
            documents = connection.execute(
                """
                SELECT external_id, title, content, source, knowledge_base,
                       version, suggested_label, effective_date
                FROM knowledge_documents
                WHERE status = 'active'
                ORDER BY id
                """
            ).fetchall()
            cases = connection.execute(
                """
                SELECT id, text, human_label, knowledge_base, source
                FROM records
                WHERE split = 'review'
                  AND reviewed = 1
                  AND human_label IS NOT NULL
                ORDER BY id
                """
            ).fetchall()
        self.backend.reset()
        if self.dense_backend is not self.backend:
            self.dense_backend.reset()
        if self.bm25_backend is not self.backend:
            self.bm25_backend.reset()
        document_count = 0
        for row in documents:
            self.add_document(
                title=row["title"],
                content=row["content"],
                knowledge_base=row["knowledge_base"],
                source=row["source"] or "",
                version=row["version"],
                suggested_label=row["suggested_label"],
                effective_date=row["effective_date"],
                external_id=row["external_id"],
            )
            document_count += 1
        for row in cases:
            self.index_case(
                record_id=row["id"],
                text=row["text"],
                human_label=row["human_label"],
                knowledge_base=row["knowledge_base"],
                source=row["source"] or "",
            )
        return {
            "documents": document_count,
            "cases": len(cases),
            "encoder_id": self.encoder_id,
            "indexed_items": len(self.backend.all_items()),
        }

    def reset(self) -> None:
        with self.database() as connection:
            connection.execute("DELETE FROM knowledge_documents")
        self.backend.reset()
        if self.dense_backend is not self.backend:
            self.dense_backend.reset()
        if self.bm25_backend is not self.backend:
            self.bm25_backend.reset()
