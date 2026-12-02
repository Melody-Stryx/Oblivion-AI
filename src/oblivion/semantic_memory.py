"""Offline semantic indexing for conversation memory using FastEmbed."""

from __future__ import annotations

import math
import sqlite3
from array import array
from threading import RLock
from pathlib import Path
from typing import Iterable, Protocol

from oblivion.config import data_directory

MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
BATCH_SIZE = 64


class Embedder(Protocol):
    def embed(self, texts: Iterable[str]): ...


class SemanticIndex:
    """Persist local text embeddings and rank past messages by cosine similarity."""

    def __init__(self, database_path: Path, embedder: Embedder | None = None) -> None:
        self.database_path = Path(database_path)
        self._embedder = embedder
        self._embed_lock = RLock()
        with self._connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS memory_embeddings (
                    message_id INTEGER PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
                    model TEXT NOT NULL,
                    vector BLOB NOT NULL
                )
            """)
            db.execute(
                "DELETE FROM memory_embeddings WHERE model != ?", (MODEL_NAME,)
            )

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.database_path, timeout=30)
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA busy_timeout=30000")
        return db

    def _model(self) -> Embedder:
        if self._embedder is None:
            try:
                from fastembed import TextEmbedding
            except ImportError as exc:
                raise RuntimeError(
                    "Semantic memory requires the fastembed package."
                ) from exc
            cache = data_directory() / "embedding-models"
            cache.mkdir(parents=True, exist_ok=True)
            self._embedder = TextEmbedding(
                model_name=MODEL_NAME, cache_dir=str(cache)
            )
        return self._embedder

    def _embed(self, texts: list[str]) -> list:
        # FastEmbed's ONNX session is shared by chat retrieval and background
        # indexing. Serialize access and ensure only one thread initializes it.
        with self._embed_lock:
            return list(self._model().embed(texts))

    def warm_up(self) -> None:
        """Load the local embedding model and initialize its inference session."""
        self._embed(["Initialize semantic memory retrieval."])

    @staticmethod
    def _pack(vector: Iterable[float]) -> bytes:
        values = array("f", (float(value) for value in vector))
        if not values:
            raise ValueError("The embedding model returned an empty vector.")
        return values.tobytes()

    @staticmethod
    def _unpack(blob: bytes) -> list[float]:
        return list(array("f", blob))

    def index_missing_batch(self, limit: int = 16) -> int:
        """Index a small batch of historical messages; call from background work only."""
        with self._connect() as db:
            rows = db.execute("""
                SELECT m.id, m.content
                FROM messages AS m
                LEFT JOIN memory_embeddings AS e ON e.message_id=m.id
                WHERE m.role IN ('user','assistant') AND e.message_id IS NULL
                ORDER BY m.id
                LIMIT ?
            """, (max(1, min(int(limit), BATCH_SIZE)),)).fetchall()
            if not rows:
                return 0
            vectors = self._embed([content[:4000] for _, content in rows])
            if len(vectors) != len(rows):
                raise RuntimeError("Embedding model returned an incomplete batch.")
            db.executemany(
                "INSERT OR REPLACE INTO memory_embeddings(message_id,model,vector) VALUES(?,?,?)",
                [
                    (message_id, MODEL_NAME, self._pack(vector))
                    for (message_id, _), vector in zip(rows, vectors)
                ],
            )
            db.commit()
            return len(rows)

    def search(
        self, query: str, *, exclude_conversation_id: str | None = None,
        limit: int = 4, minimum_similarity: float = 0.30,
    ) -> list[dict[str, str]]:
        query = query.strip()
        if not query:
            return []
        with self._connect() as db:
            count_sql = """
                SELECT COUNT(*) FROM messages
                WHERE role IN ('user','assistant')
            """
            count_params: tuple[object, ...] = ()
            if exclude_conversation_id:
                count_sql += " AND conversation_id != ?"
                count_params = (exclude_conversation_id,)
            if db.execute(count_sql, count_params).fetchone()[0] == 0:
                return []

            rows_available = db.execute(
                "SELECT 1 FROM memory_embeddings WHERE model=? LIMIT 1",
                (MODEL_NAME,),
            ).fetchone()
            if rows_available is None or self._embedder is None:
                # Never initialize FastEmbed on the GUI thread during chat.
                # Startup warm-up and incremental indexing own initialization.
                return []
            query_vector = self._unpack(
                self._embed([QUERY_PREFIX + query[:3900]])[0]
            )
            query_norm = math.sqrt(sum(value * value for value in query_vector)) or 1.0
            sql = """
                SELECT m.conversation_id, c.title, m.role, m.content, m.created_at,
                       e.vector
                FROM memory_embeddings AS e
                JOIN messages AS m ON m.id=e.message_id
                JOIN conversations AS c ON c.id=m.conversation_id
                WHERE e.model=? AND m.role IN ('user','assistant')
            """
            params: list[object] = [MODEL_NAME]
            if exclude_conversation_id:
                sql += " AND m.conversation_id != ?"
                params.append(exclude_conversation_id)
            rows = db.execute(sql, params).fetchall()

        results = []
        for conversation_id, title, role, content, created_at, blob in rows:
            vector = self._unpack(blob)
            if len(vector) != len(query_vector):
                continue
            norm = math.sqrt(sum(value * value for value in vector)) or 1.0
            similarity = sum(a * b for a, b in zip(query_vector, vector)) / (
                query_norm * norm
            )
            if similarity >= minimum_similarity:
                results.append({
                    "conversation_id": conversation_id,
                    "title": title,
                    "role": role,
                    "content": content,
                    "created_at": created_at,
                    "score": f"{similarity:.6f}",
                })
        results.sort(
            key=lambda item: (float(item["score"]), item["created_at"]),
            reverse=True,
        )
        return results[:max(1, min(int(limit), 10))]
