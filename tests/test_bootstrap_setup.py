import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bootstrap import ollama_api_ready, ollama_model_installed, normalize_ollama_url, persist_ollama_url, read_env_file


class BootstrapSetupTests(unittest.TestCase):
    def test_reads_existing_launcher_configuration(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / ".env"
            path.write_text("OBLIVION_CHAT_MODEL=qwen2.5vl:7b\nCUSTOM=value\n", encoding="utf-8")
            self.assertEqual(read_env_file(path), {
                "OBLIVION_CHAT_MODEL": "qwen2.5vl:7b",
                "CUSTOM": "value",
            })

    def test_repairs_malformed_ollama_url_to_local_default(self):
        malformed = "http://127.0.0.1:X7b\\nOBLIVION_CLOUD_BASE_URL=\\nOBLIVION_CLOUD_MODEL="
        self.assertEqual(normalize_ollama_url(malformed), "http://127.0.0.1:11434")

    def test_preserves_valid_custom_ollama_url(self):
        self.assertEqual(
            normalize_ollama_url("http://192.168.1.20:11434/"),
            "http://192.168.1.20:11434",
        )

    def test_persists_repaired_url_without_removing_other_settings(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / ".env"
            path.write_text(
                "OBLIVION_OLLAMA_URL=http://127.0.0.1:X7b\\nOBLIVION_CLOUD_MODEL=\\n"
                "OBLIVION_CHAT_MODEL=qwen2.5vl:7b\\n",
                encoding="utf-8",
            )
            persist_ollama_url(path, "http://127.0.0.1:11434")
            content = path.read_text(encoding="utf-8")
            self.assertIn("OBLIVION_OLLAMA_URL=http://127.0.0.1:11434", content)
            self.assertIn("OBLIVION_CHAT_MODEL=qwen2.5vl:7b", content)

    def test_api_readiness_returns_true_for_healthy_server(self):
        class Response:
            status = 200
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
        with patch("bootstrap.ollama_request", return_value=Response()):
            self.assertTrue(ollama_api_ready("http://127.0.0.1:11434"))

    def test_api_readiness_returns_false_when_server_is_unavailable(self):
        with patch("bootstrap.ollama_request", side_effect=OSError("connection refused")):
            self.assertFalse(ollama_api_ready("http://127.0.0.1:11434"))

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
