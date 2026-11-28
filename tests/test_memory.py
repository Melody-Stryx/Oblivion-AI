import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cryptography.fernet import Fernet

from oblivion.memory import EncryptedMemory


class EncryptedMemoryTests(unittest.TestCase):
    def test_round_trip_and_order(self):
        with tempfile.TemporaryDirectory() as folder:
            store = {}
            with patch("oblivion.memory.keyring.get_password", side_effect=lambda service, name: store.get((service, name))), \
                 patch("oblivion.memory.keyring.set_password", side_effect=lambda service, name, value: store.__setitem__((service, name), value)):
                memory = EncryptedMemory(Path(folder) / "memory.sqlite3")
                memory.remember_turn("user", "Hello")
                memory.remember_turn("assistant", "Hello there.")
                self.assertEqual(memory.recent_turns(), [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hello there."},
                ])

    def test_rejects_invalid_role(self):
        with tempfile.TemporaryDirectory() as folder:
            store = {}
            with patch("oblivion.memory.keyring.get_password", side_effect=lambda service, name: store.get((service, name))), \
                 patch("oblivion.memory.keyring.set_password", side_effect=lambda service, name, value: store.__setitem__((service, name), value)):
                memory = EncryptedMemory(Path(folder) / "memory.sqlite3")
                with self.assertRaises(ValueError):
                    memory.remember_turn("system", "not allowed")

    def test_database_does_not_contain_plaintext(self):
        with tempfile.TemporaryDirectory() as folder:
            store = {}
            with patch("oblivion.memory.keyring.get_password", side_effect=lambda service, name: store.get((service, name))), \
                 patch("oblivion.memory.keyring.set_password", side_effect=lambda service, name, value: store.__setitem__((service, name), value)):
                path = Path(folder) / "memory.sqlite3"
                memory = EncryptedMemory(path)
                memory.remember_turn("user", "this should be encrypted")
                with memory._connect() as db:
                    blob = db.execute("SELECT encrypted_content FROM conversation").fetchone()[0]
                self.assertNotIn(b"this should be encrypted", blob)


if __name__ == "__main__":
    unittest.main()
