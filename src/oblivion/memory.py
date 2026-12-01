from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
import os
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import keyring
from cryptography.fernet import Fernet, InvalidToken

SERVICE_NAME = "OblivionAI"
KEY_NAME = "memory-encryption-key"
DEFAULT_TRAITS = {"curiosity": 80, "initiative": 55, "warmth": 65, "verbosity": 45}


def default_data_dir() -> Path:
    root = os.getenv("LOCALAPPDATA")
    if root:
        return Path(root) / "Oblivion" / "data"
    return Path.home() / ".local" / "share" / "oblivion"


class EncryptedMemory:
    """Encrypted, local memory for conversations, experiences and learned knowledge."""

    def __init__(self, database: Path | None = None) -> None:
        self.directory = database.parent if database else default_data_dir()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.database = database or (self.directory / "memory.sqlite3")
        key = keyring.get_password(SERVICE_NAME, KEY_NAME)
        if key is None:
            key = Fernet.generate_key().decode("ascii")
            keyring.set_password(SERVICE_NAME, KEY_NAME, key)
            if keyring.get_password(SERVICE_NAME, KEY_NAME) != key:
                raise RuntimeError("The operating system could not securely store Oblivion's memory key.")
        self.cipher = Fernet(key.encode("ascii"))
        self._initialise()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database, timeout=15.0)
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=NORMAL")
        connection.execute("PRAGMA busy_timeout=15000")
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        db = self._connect()
        try:
            with db:
                yield db
        finally:
            db.close()

    def _initialise(self) -> None:
        with self._connection() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS conversation (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    encrypted_content BLOB NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS experience (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source TEXT NOT NULL,
                    encrypted_content BLOB NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS knowledge (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category TEXT NOT NULL,
                    encrypted_content BLOB NOT NULL,
                    confidence REAL NOT NULL DEFAULT 0.7,
                    source TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    expires_at TEXT
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS beliefs (
                    fingerprint TEXT PRIMARY KEY,
                    domain TEXT NOT NULL,
                    encrypted_content BLOB NOT NULL,
                    confidence REAL NOT NULL,
                    status TEXT NOT NULL,
                    source TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    expires_at TEXT
                )
            """)
            for table in ("knowledge", "beliefs"):
                columns = {row[1] for row in db.execute(f"PRAGMA table_info({table})").fetchall()}
                if "expires_at" not in columns:
                    db.execute(f"ALTER TABLE {table} ADD COLUMN expires_at TEXT")
            db.execute("""
                CREATE TABLE IF NOT EXISTS identity_state (
                    id INTEGER PRIMARY KEY CHECK(id=1),
                    encrypted_content BLOB NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS identity_revisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    encrypted_content BLOB NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS secure_settings (
                    key TEXT PRIMARY KEY,
                    encrypted_value BLOB NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)

    def _decrypt(self, encrypted: bytes) -> str:
        try:
            return self.cipher.decrypt(encrypted).decode("utf-8")
        except (InvalidToken, UnicodeDecodeError) as exc:
            raise RuntimeError("Oblivion's encrypted memory could not be read; data was not discarded.") from exc

    def remember_turn(self, role: str, content: str) -> None:
        if role not in {"user", "assistant"}:
            raise ValueError("Only user and assistant conversation turns can be stored.")
        if not content.strip():
            return
        encrypted = self.cipher.encrypt(content.encode("utf-8"))
        with self._connection() as db:
            db.execute("INSERT INTO conversation(role, encrypted_content) VALUES (?, ?)", (role, encrypted))

    def recent_turns(self, limit: int = 16) -> list[dict[str, str]]:
        limit = max(1, min(int(limit), 100))
        with self._connection() as db:
            rows = db.execute(
                "SELECT role, encrypted_content FROM conversation ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [{"role": role, "content": self._decrypt(encrypted)} for role, encrypted in reversed(rows)]

    def remember_experience(self, source: str, content: str) -> int | None:
        if not source.strip() or not content.strip():
            return None
        encrypted = self.cipher.encrypt(content.encode("utf-8"))
        with self._connection() as db:
            cursor = db.execute(
                "INSERT INTO experience(source, encrypted_content) VALUES (?, ?)", (source[:80], encrypted)
            )
            return int(cursor.lastrowid)

    def recent_experiences(self, limit: int = 20) -> list[dict[str, str]]:
        limit = max(1, min(int(limit), 100))
        with self._connection() as db:
            rows = db.execute(
                "SELECT source, encrypted_content, created_at FROM experience ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [
            {"source": source, "content": self._decrypt(encrypted), "created_at": created}
            for source, encrypted, created in reversed(rows)
        ]

    def remember_knowledge(self, category: str, content: str, confidence: float, source: str,
                           expires_in_days: int | None = None) -> None:
        text = content.strip()
        if not text:
            return
        confidence = max(0.0, min(float(confidence), 1.0))
        if expires_in_days is None and category == "hypothesis":
            expires_in_days = 30
        expires_at = (
            (datetime.now(timezone.utc) + timedelta(days=max(0, int(expires_in_days)))).strftime("%Y-%m-%d %H:%M:%S")
            if expires_in_days is not None else None
        )
        encrypted = self.cipher.encrypt(text.encode("utf-8"))
        normalised = " ".join(text.casefold().split())
        with self._connection() as db:
            rows = db.execute(
                "SELECT id, encrypted_content, confidence FROM knowledge WHERE category=?",
                (category[:40],),
            ).fetchall()
            for item_id, existing_encrypted, existing_confidence in rows:
                existing = " ".join(self._decrypt(existing_encrypted).casefold().split())
                if existing == normalised:
                    db.execute(
                        "UPDATE knowledge SET confidence=?, source=?, updated_at=CURRENT_TIMESTAMP, expires_at=? WHERE id=?",
                        (max(confidence, float(existing_confidence)), source[:80], expires_at, item_id),
                    )
                    return
            db.execute(
                "INSERT INTO knowledge(category, encrypted_content, confidence, source, expires_at) VALUES (?, ?, ?, ?, ?)",
                (category[:40], encrypted, confidence, source[:80], expires_at),
            )

    def learned_knowledge(self, limit: int = 20, include_expired: bool = False) -> list[dict[str, str | float]]:
        limit = max(1, min(int(limit), 100))
        with self._connection() as db:
            rows = db.execute(
                "SELECT id, category, encrypted_content, confidence, source, updated_at, expires_at FROM knowledge "
                + ("" if include_expired else "WHERE expires_at IS NULL OR expires_at > CURRENT_TIMESTAMP ")
                + "ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {"id": item_id, "category": category, "content": self._decrypt(encrypted), "confidence": confidence,
             "source": source, "updated_at": updated_at, "expires_at": expires_at}
            for item_id, category, encrypted, confidence, source, updated_at, expires_at in rows
        ]


    def remember_belief(self, domain: str, subject: str, relation: str, value: str,
                        confidence: float, evidence: str, source: str,
                        status: str = "hypothesis", expires_in_days: int | None = None) -> None:
        """Store a revisable belief while retaining its encrypted revision history."""
        parts = [str(x).strip() for x in (domain, subject, relation, value, evidence)]
        if not all(parts) or status not in {"hypothesis", "observed", "verified", "rejected"}:
            return
        domain, subject, relation, value, evidence = parts
        confidence = max(0.0, min(float(confidence), 1.0))
        if expires_in_days is None:
            expires_in_days = 30 if status == "hypothesis" else (180 if status == "observed" else None)
        expires_at = (
            (datetime.now(timezone.utc) + timedelta(days=max(0, int(expires_in_days)))).strftime("%Y-%m-%d %H:%M:%S")
            if expires_in_days is not None else None
        )
        identity = "\x1f".join((domain.casefold(), subject.casefold(), relation.casefold()))
        fingerprint = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        history = []
        with self._connection() as db:
            previous = db.execute(
                "SELECT encrypted_content, confidence, status, source, updated_at, expires_at FROM beliefs WHERE fingerprint=?",
                (fingerprint,),
            ).fetchone()
            if previous:
                previous_payload = json.loads(self._decrypt(previous[0]))
                if previous[2] == "verified" and status == "hypothesis":
                    return
                changed = (
                    previous_payload.get("value") != value[:500]
                    or previous[2] != status
                    or previous[3] != source[:80]
                    or previous_payload.get("evidence") != evidence[:1200]
                )
                history = list(previous_payload.get("history", []))
                if changed:
                    history.append({
                        "value": previous_payload.get("value", ""),
                        "confidence": float(previous[1]),
                        "status": previous[2],
                        "source": previous[3],
                        "evidence": previous_payload.get("evidence", ""),
                        "updated_at": previous[4],
                        "expires_at": previous[5],
                    })
                    history = history[-20:]
            payload = json.dumps({
                "subject": subject[:180], "relation": relation[:120],
                "value": value[:500], "evidence": evidence[:1200], "history": history,
            }, ensure_ascii=False)
            encrypted = self.cipher.encrypt(payload.encode("utf-8"))
            db.execute(
                """INSERT INTO beliefs(fingerprint, domain, encrypted_content, confidence, status, source, expires_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(fingerprint) DO UPDATE SET encrypted_content=excluded.encrypted_content,
                   confidence=excluded.confidence, status=excluded.status, source=excluded.source,
                   updated_at=CURRENT_TIMESTAMP, expires_at=excluded.expires_at""",
                (fingerprint, domain[:80], encrypted, confidence, status, source[:80], expires_at),
            )

    @staticmethod
    def _relevance_tokens(text: str) -> set[str]:
        stopwords = {
            "about", "after", "again", "also", "and", "are", "because", "been", "before",
            "being", "but", "can", "could", "does", "for", "from", "have", "into", "its",
            "just", "like", "more", "most", "not", "our", "out", "over", "same", "should",
            "that", "the", "their", "them", "then", "there", "these", "they", "this", "those",
            "through", "under", "was", "were", "what", "when", "where", "which", "while",
            "with", "would", "you", "your",
        }
        return {
            token for token in re.findall(r"[a-z0-9][a-z0-9_+#.-]{1,}", text.casefold())
            if token not in stopwords
        }

    def relevant_knowledge(self, query: str, limit: int = 12) -> list[dict[str, str | float]]:
        """Return only durable knowledge with a meaningful connection to the active topic."""
        query_tokens = self._relevance_tokens(query)
        if not query_tokens:
            return []
        candidates = self.learned_knowledge(100)
        ranked = []
        for item in candidates:
            content_tokens = self._relevance_tokens(
                f"{item['category']} {item['content']} {item['source']}"
            )
            overlap = query_tokens & content_tokens
            if not overlap:
                continue
            score = len(overlap) / (len(query_tokens) ** 0.5 * max(1, len(content_tokens)) ** 0.5)
            if item["category"] == "correction":
                score *= 1.25
            ranked.append((score, item))
        ranked.sort(key=lambda pair: (pair[0], str(pair[1]["updated_at"])), reverse=True)
        return [item for _, item in ranked[:max(1, min(int(limit), 50))]]

    def relevant_beliefs(self, query: str, limit: int = 20) -> list[dict[str, str | float]]:
        """Rank revisable beliefs against the active topic instead of dumping recent beliefs."""
        query_tokens = self._relevance_tokens(query)
        if not query_tokens:
            return []
        candidates = self.learned_beliefs(limit=200)
        ranked = []
        for item in candidates:
            content_tokens = self._relevance_tokens(
                f"{item['domain']} {item['subject']} {item['relation']} {item['value']} {item['evidence']}"
            )
            overlap = query_tokens & content_tokens
            if not overlap:
                continue
            score = len(overlap) / (len(query_tokens) ** 0.5 * max(1, len(content_tokens)) ** 0.5)
            if item["status"] == "verified":
                score *= 1.1
            ranked.append((score, item))
        ranked.sort(key=lambda pair: (pair[0], str(pair[1]["updated_at"])), reverse=True)
        return [item for _, item in ranked[:max(1, min(int(limit), 50))]]

    def learned_beliefs(self, domain: str | None = None, limit: int = 40,
                        include_expired: bool = False) -> list[dict[str, str | float]]:
        limit = max(1, min(int(limit), 200))
        with self._connection() as db:
            conditions = []
            params_list = []
            if domain:
                conditions.append("domain=?")
                params_list.append(domain)
            if not include_expired:
                conditions.append("(expires_at IS NULL OR expires_at > CURRENT_TIMESTAMP)")
            query = (
                "SELECT domain, encrypted_content, confidence, status, source, updated_at, expires_at "
                "FROM beliefs "
                + ("WHERE " + " AND ".join(conditions) + " " if conditions else "")
                + "ORDER BY updated_at DESC LIMIT ?"
            )
            params_list.append(limit)
            rows = db.execute(query, tuple(params_list)).fetchall()
        result = []
        for name, encrypted, confidence, status, source, updated_at, expires_at in rows:
            result.append({
                "domain": name, **json.loads(self._decrypt(encrypted)),
                "confidence": confidence, "status": status, "source": source,
                "updated_at": updated_at, "expires_at": expires_at,
            })
        return result

    def update_knowledge(self, item_id: int, content: str, category: str | None = None,
                         confidence: float | None = None, source: str | None = None) -> bool:
        content = content.strip()
        if not content:
            return False
        with self._connection() as db:
            row = db.execute("SELECT category, confidence, source FROM knowledge WHERE id=?", (int(item_id),)).fetchone()
            if not row:
                return False
            encrypted = self.cipher.encrypt(content.encode("utf-8"))
            db.execute(
                "UPDATE knowledge SET encrypted_content=?, category=?, confidence=?, source=?, updated_at=CURRENT_TIMESTAMP WHERE id=?",
                (encrypted, (category or row[0])[:40],
                 max(0.0, min(float(confidence if confidence is not None else row[1]), 1.0)),
                 (source or row[2])[:80], int(item_id)),
            )
        return True

    def delete_knowledge(self, item_id: int) -> bool:
        with self._connection() as db:
            cursor = db.execute("DELETE FROM knowledge WHERE id=?", (int(item_id),))
            return cursor.rowcount > 0

    def delete_belief(self, domain: str, subject: str, relation: str) -> bool:
        identity = "\x1f".join((domain.casefold(), subject.casefold(), relation.casefold()))
        fingerprint = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        with self._connection() as db:
            cursor = db.execute("DELETE FROM beliefs WHERE fingerprint=?", (fingerprint,))
            return cursor.rowcount > 0

    def get_identity(self, default_identity: str) -> str:
        """Load Oblivion's persistent identity, seeding it once from the bundled baseline."""
        with self._connection() as db:
            row = db.execute("SELECT encrypted_content FROM identity_state WHERE id=1").fetchone()
            if row:
                return self._decrypt(row[0])
            encrypted = self.cipher.encrypt(default_identity.encode("utf-8"))
            db.execute(
                "INSERT INTO identity_state(id, encrypted_content) VALUES (1, ?)",
                (encrypted,),
            )
            return default_identity

    def revise_identity(self, content: str, reason: str, evidence: str,
                        author: str = "oblivion") -> bool:
        """Persist an explicit identity revision and retain the prior version with its rationale."""
        content = content.strip()
        reason = reason.strip()
        evidence = evidence.strip()
        if not content or not reason or not evidence:
            return False
        with self._connection() as db:
            row = db.execute(
                "SELECT encrypted_content FROM identity_state WHERE id=1"
            ).fetchone()
            if not row:
                return False
            previous = self._decrypt(row[0])
            if previous == content:
                return False
            revision = json.dumps({
                "previous_identity": previous,
                "reason": reason[:1000],
                "evidence": evidence[:2000],
                "author": author[:40],
            }, ensure_ascii=False)
            db.execute(
                "INSERT INTO identity_revisions(encrypted_content) VALUES (?)",
                (self.cipher.encrypt(revision.encode("utf-8")),),
            )
            db.execute(
                "UPDATE identity_state SET encrypted_content=?, updated_at=CURRENT_TIMESTAMP WHERE id=1",
                (self.cipher.encrypt(content.encode("utf-8")),),
            )
        return True

    def identity_revisions(self, limit: int = 20) -> list[dict[str, str]]:
        limit = max(1, min(int(limit), 100))
        with self._connection() as db:
            rows = db.execute(
                "SELECT encrypted_content, created_at FROM identity_revisions ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {**json.loads(self._decrypt(encrypted)), "created_at": created_at}
            for encrypted, created_at in reversed(rows)
        ]

    def get_setting(self, key: str, default: str | None = None) -> str | None:
        with self._connection() as db:
            row = db.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return row[0] if row else default

    def set_setting(self, key: str, value: str | int | float) -> None:
        with self._connection() as db:
            db.execute(
                "INSERT INTO settings(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, str(value)),
            )

    def set_secure_setting(self, key: str, value: str) -> None:
        encrypted = self.cipher.encrypt(value.encode("utf-8"))
        with self._connection() as db:
            db.execute(
                "INSERT INTO secure_settings(key, encrypted_value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET encrypted_value=excluded.encrypted_value, updated_at=CURRENT_TIMESTAMP",
                (key[:120], encrypted),
            )

    def get_secure_setting(self, key: str) -> str | None:
        with self._connection() as db:
            row = db.execute(
                "SELECT encrypted_value FROM secure_settings WHERE key=?", (key,)
            ).fetchone()
        return self._decrypt(row[0]) if row else None

    def delete_secure_setting(self, key: str) -> bool:
        with self._connection() as db:
            cursor = db.execute("DELETE FROM secure_settings WHERE key=?", (key,))
            return cursor.rowcount > 0

    def traits(self) -> dict[str, int]:
        result = {}
        for key, default in DEFAULT_TRAITS.items():
            try:
                result[key] = max(0, min(100, int(self.get_setting(f"trait_{key}", str(default)))))
            except (TypeError, ValueError):
                result[key] = default
        return result

    def clear_conversation(self) -> None:
        with self._connection() as db:
            db.execute("DELETE FROM conversation")
