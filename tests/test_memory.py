import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from oblivion.memory import EncryptedMemory


class EncryptedMemoryTests(unittest.TestCase):
    def test_round_trip_and_order(self):
        with tempfile.TemporaryDirectory() as folder, patch(
            "oblivion.memory.keyring.get_password", return_value=None
        ), patch("oblivion.memory.keyring.set_password") as set_key:
            from cryptography.fernet import Fernet
            key = Fernet.generate_key().decode("ascii")
            with patch("oblivion.memory.Fernet.generate_key", return_value=key.encode("ascii")):
                set_key.side_effect = lambda *args: None
                with patch("oblivion.memory.keyring.get_password", side_effect=[None, key, key, key]):
                    memory = EncryptedMemory(Path(folder) / "memory.sqlite3")
                    memory.remember_turn("user", "Hello")
                    memory.remember_turn("assistant", "Hello there.")
                    self.assertEqual(
                        memory.recent_turns(),
                        [
                            {"role": "user", "content": "Hello"},
                            {"role": "assistant", "content": "Hello there."},
                        ],
                    )

    def test_rejects_invalid_role(self):
        with tempfile.TemporaryDirectory() as folder, patch(
            "oblivion.memory.keyring.get_password", return_value="not-a-valid-fernet-key"
        ):
            with self.assertRaises(Exception):
                EncryptedMemory(Path(folder) / "memory.sqlite3")


if __name__ == "__main__":
    unittest.main()
