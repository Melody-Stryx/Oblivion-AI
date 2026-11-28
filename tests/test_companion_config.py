import os
import unittest
from unittest.mock import patch

from oblivion.companion import ChatConfig


class ChatConfigTests(unittest.TestCase):
    def test_missing_chat_model_uses_default(self):
        with patch.dict(os.environ, {}, clear=True):
            config = ChatConfig.from_environment()
        self.assertEqual(config.ollama_model, "qwen2.5vl:7b")
        self.assertTrue(config.local_ready)

    def test_legacy_vision_model_is_used_when_chat_model_is_missing(self):
        with patch.dict(os.environ, {"OBLIVION_OLLAMA_MODEL": "custom-model"}, clear=True):
            config = ChatConfig.from_environment()
        self.assertEqual(config.ollama_model, "custom-model")

    def test_explicit_chat_model_takes_priority(self):
        with patch.dict(os.environ, {
            "OBLIVION_CHAT_MODEL": "chat-model",
            "OBLIVION_OLLAMA_MODEL": "vision-model",
        }, clear=True):
            config = ChatConfig.from_environment()
        self.assertEqual(config.ollama_model, "chat-model")


if __name__ == "__main__":
    unittest.main()
