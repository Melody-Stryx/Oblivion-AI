import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from oblivion.app import migrate_builtin_model_defaults
from oblivion.companion import ChatConfig, DEFAULT_CHAT_MODEL


class ModelMigrationTests(unittest.TestCase):
    def test_removes_legacy_server_settings_and_adds_embedded_model_id(self):
        with tempfile.TemporaryDirectory() as folder:
            env_path = Path(folder) / ".env"
            env_path.write_text(
                "OBLIVION_OLLAMA_URL=http://127.0.0.1:11434\n"
                "OBLIVION_OLLAMA_MODEL=qwen3.5:9b\n"
                "OBLIVION_CHAT_MODEL=qwen3.5:9b\n"
                "CUSTOM_SETTING=keep-me\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                self.assertTrue(migrate_builtin_model_defaults(env_path))
                config = ChatConfig.from_environment()
                self.assertEqual(config.model_id, DEFAULT_CHAT_MODEL)
                self.assertTrue(config.local_ready)
            saved = env_path.read_text(encoding="utf-8")
            self.assertNotIn("OBLIVION_OLLAMA", saved)
            self.assertNotIn("OBLIVION_CHAT_MODEL", saved)
            self.assertIn(f"OBLIVION_MODEL_ID={DEFAULT_CHAT_MODEL}", saved)
            self.assertIn("CUSTOM_SETTING=keep-me", saved)

    def test_preserves_custom_embedded_model_id(self):
        with tempfile.TemporaryDirectory() as folder:
            env_path = Path(folder) / ".env"
            env_path.write_text(
                "OBLIVION_MODEL_ID=custom/local-model\nOBLIVION_CHAT_CONTEXT=8192\nCUSTOM_SETTING=keep-me\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"OBLIVION_MODEL_ID": "custom/local-model"}, clear=True):
                self.assertFalse(migrate_builtin_model_defaults(env_path))
                self.assertEqual(ChatConfig.from_environment().model_id, "custom/local-model")
            self.assertIn("OBLIVION_MODEL_ID=custom/local-model", env_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
