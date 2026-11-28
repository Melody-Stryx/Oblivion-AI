import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bootstrap import ollama_model_installed, read_env_file


class BootstrapSetupTests(unittest.TestCase):
    def test_reads_existing_launcher_configuration(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / ".env"
            path.write_text("OBLIVION_CHAT_MODEL=qwen2.5vl:7b\nCUSTOM=value\n", encoding="utf-8")
            self.assertEqual(read_env_file(path), {
                "OBLIVION_CHAT_MODEL": "qwen2.5vl:7b",
                "CUSTOM": "value",
            })

    def test_detects_exact_installed_model(self):
        class Response:
            status = 200
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def read(self):
                return json.dumps({"models": [{"name": "qwen2.5vl:7b"}]}).encode("utf-8")
        with patch("bootstrap.ollama_request", return_value=Response()):
            self.assertTrue(ollama_model_installed("http://127.0.0.1:11434", "qwen2.5vl:7b"))

    def test_does_not_match_a_different_model_tag(self):
        class Response:
            status = 200
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def read(self):
                return json.dumps({"models": [{"name": "qwen2.5vl:latest"}]}).encode("utf-8")
        with patch("bootstrap.ollama_request", return_value=Response()):
            self.assertFalse(ollama_model_installed("http://127.0.0.1:11434", "qwen2.5vl:7b"))


if __name__ == "__main__":
    unittest.main()
