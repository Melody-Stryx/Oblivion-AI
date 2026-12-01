import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bootstrap import MODEL_FILES, ensure_local_model_files


class BootstrapSetupTests(unittest.TestCase):
    def test_existing_model_files_are_reused_without_network_access(self):
        with tempfile.TemporaryDirectory() as folder:
            model_dir = Path(folder) / "Oblivion" / "models" / "qwen3.5-9b"
            model_dir.mkdir(parents=True)
            for filename in MODEL_FILES:
                (model_dir / filename).write_bytes(b"x" * (1024 * 1024 + 1))
            with patch.dict(os.environ, {"LOCALAPPDATA": folder}, clear=False), \
                 patch("bootstrap.urllib.request.urlopen") as open_url:
                ensure_local_model_files(lambda *_: None)
                open_url.assert_not_called()

    def test_missing_model_files_download_atomically(self):
        class Response:
            headers = {"Content-Length": str(1024 * 1024 + 10)}
            def __init__(self):
                self.remaining = self.headers["Content-Length"]
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def read(self, _size=-1):
                if not self.remaining:
                    return b""
                self.remaining = ""
                return b"x" * (1024 * 1024 + 10)

        with tempfile.TemporaryDirectory() as folder:
            with patch.dict(os.environ, {"LOCALAPPDATA": folder}, clear=False), \
                 patch("bootstrap.shutil.disk_usage") as disk_usage, \
                 patch("bootstrap.urllib.request.urlopen", side_effect=lambda *a, **k: Response()) as open_url:
                disk_usage.return_value = type("Usage", (), {"free": 20 * 1024 ** 3})()
                statuses = []
                ensure_local_model_files(lambda kind, value: statuses.append((kind, value)))
                self.assertEqual(open_url.call_count, 2)
                model_dir = Path(folder) / "Oblivion" / "models" / "qwen3.5-9b"
                for filename in MODEL_FILES:
                    self.assertGreater((model_dir / filename).stat().st_size, 1024 * 1024)
                    self.assertFalse((model_dir / (filename + ".download")).exists())
                self.assertTrue(any("Downloading Oblivion's local model" in value for _, value in statuses))

    def test_old_oblivion_server_is_stopped_without_showing_a_console(self):
        with tempfile.TemporaryDirectory() as folder:
            legacy_log = Path(folder) / "Oblivion" / "logs" / "ollama-serve.log"
            legacy_log.parent.mkdir(parents=True)
            legacy_log.write_text("previously launched by Oblivion", encoding="utf-8")
            with patch.dict(os.environ, {"LOCALAPPDATA": folder}, clear=False), \
                 patch("bootstrap.subprocess.run") as run:
                from bootstrap import stop_legacy_model_server
                stop_legacy_model_server()
            run.assert_called_once()
            args, kwargs = run.call_args
            self.assertIn("powershell.exe", args[0][0])
            self.assertIn("ollama.exe", args[0][-1])
            self.assertIn("serve", args[0][-1])
            self.assertEqual(kwargs["stdout"], __import__("subprocess").DEVNULL)
            self.assertEqual(kwargs["stderr"], __import__("subprocess").DEVNULL)
            self.assertNotEqual(kwargs["creationflags"], 0)

    def test_legacy_server_is_not_touched_without_oblivion_log(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.dict(os.environ, {"LOCALAPPDATA": folder}, clear=False), \
                 patch("bootstrap.subprocess.run") as run:
                from bootstrap import stop_legacy_model_server
                stop_legacy_model_server()
            run.assert_not_called()

    def test_launcher_contains_no_model_server_startup(self):
        source = Path("bootstrap.py").read_text(encoding="utf-8").casefold()
        for forbidden in ("ollama serve", "ensure_ollama_server", "pull_ollama_model", "install_ollama"):
            self.assertNotIn(forbidden, source)


if __name__ == "__main__":
    unittest.main()
