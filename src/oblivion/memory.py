from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import keyring
from cryptography.fernet import Fernet, InvalidToken


SERVICE_NAME = "OblivionAI"
KEY_NAME = "memory-encryption-key"


def default_data_dir() -> Path:
    root = os.getenv("LOCALAPPDATA")
    if root:
        return Path(root) / "Oblivion" / "data"
    return Path.home() / ".local" / "share" / "oblivion"


class EncryptedMemory:
    """Encrypted, local conversation memory. The encryption key lives in the OS key store."""

    def __init__(self, database: Path | None = None) -> None:
        self.directory = (database.parent if database else default_data_dir())
        self.directory.mkdir(parents=True, exist_ok=True)
        self.database = database or (self.directory / "memory.sqlite3")
        key = keyring.get_password(SERVICE_NAME, KEY_NAME)
        if key is None:
            key = Fernet.generate_key().decode("ascii")
            keyring.set_password(SERVICE_NAME, KEY_NAME, key)
            # Refuse to create an unencrypted fallback if the OS key store is unavailable.
            if keyring.get_password(SERVICE_NAME, KEY_NAME) != key:
                raise RuntimeError("The operating system could not securely store Oblivion's memory key.")
        self.cipher = Fernet(key.encode("ascii"))
        self._initialise()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database)
        connection.execute("PRAGMA journal_mode=WAL")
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

    def remember_turn(self, role: str, content: str) -> None:
        if role not in {"user", "assistant"}:
            raise ValueError("Only user and assistant conversation turns can be stored.")
        if not content.strip():
            return
        encrypted = self.cipher.encrypt(content.encode("utf-8"))
        with self._connection() as db:
            db.execute(
                "INSERT INTO conversation(role, encrypted_content) VALUES (?, ?)",
                (role, encrypted),
            )

    def recent_turns(self, limit: int = 16) -> list[dict[str, str]]:
        limit = max(1, min(int(limit), 100))
        with self._connection() as db:
            rows = db.execute(
                "SELECT role, encrypted_content FROM conversation ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        turns = []
        for role, encrypted in reversed(rows):
            try:
                content = self.cipher.decrypt(encrypted).decode("utf-8")
            except (InvalidToken, UnicodeDecodeError) as exc:
                raise RuntimeError("Oblivion's encrypted memory could not be read; data was not discarded.") from exc
            turns.append({"role": role, "content": content})
        return turns

    def clear_conversation(self) -> None:
        with self._connection() as db:
            db.execute("DELETE FROM conversation")
