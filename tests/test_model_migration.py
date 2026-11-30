import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from oblivion.app import migrate_builtin_model_defaults
from oblivion.companion import DEFAULT_CHAT_MODEL, LEGACY_DEFAULT_CHAT_MODEL


class ModelMigrationTests(unittest.TestCase):
    def test_migrates_only_the_old_bundled_defaults(self):
        with tempfile.TemporaryDirectory() as folder:
            env_path = Path(folder) / ".env"
            env_path.write_text(
                f"OBLIVION_OLLAMA_MODEL={LEGACY_DEFAULT_CHAT_MODEL}\n"
                f"OBLIVION_CHAT_MODEL={LEGACY_DEFAULT_CHAT_MODEL}\n"
                "CUSTOM_SETTING=keep-me\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {
                "OBLIVION_OLLAMA_MODEL": LEGACY_DEFAULT_CHAT_MODEL,
                "OBLIVION_CHAT_MODEL": LEGACY_DEFAULT_CHAT_MODEL,
            }, clear=True):
                self.assertTrue(migrate_builtin_model_defaults(env_path))
                # The active process must use the migrated default immediately.
                self.assertEqual(os.environ["OBLIVION_CHAT_MODEL"], DEFAULT_CHAT_MODEL)
                self.assertEqual(os.environ["OBLIVION_OLLAMA_MODEL"], DEFAULT_CHAT_MODEL)

            saved = env_path.read_text(encoding="utf-8")
            self.assertIn(f"OBLIVION_OLLAMA_MODEL={DEFAULT_CHAT_MODEL}", saved)
            self.assertIn(f"OBLIVION_CHAT_MODEL={DEFAULT_CHAT_MODEL}", saved)
            self.assertIn("CUSTOM_SETTING=keep-me", saved)

    def test_preserves_custom_models(self):
        with tempfile.TemporaryDirectory() as folder:
            env_path = Path(folder) / ".env"
            env_path.write_text(
                "OBLIVION_OLLAMA_MODEL=custom-vision\n"
                "OBLIVION_CHAT_MODEL=custom-chat\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {
                "OBLIVION_OLLAMA_MODEL": "custom-vision",
                "OBLIVION_CHAT_MODEL": "custom-chat",
            }, clear=True):
                self.assertFalse(migrate_builtin_model_defaults(env_path))
            self.assertIn("OBLIVION_OLLAMA_MODEL=custom-vision", env_path.read_text(encoding="utf-8"))
            self.assertIn("OBLIVION_CHAT_MODEL=custom-chat", env_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
