import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from oblivion.updater import RuntimeUpdateError, RuntimeUpdateManager, _extract_safely


class RuntimeUpdaterTests(unittest.TestCase):
    def test_skips_release_already_installed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            runtime = root / "_OblivionRuntime"
            runtime.mkdir()
            (runtime / ".release-version").write_text("runtime-10", encoding="utf-8")
            manager = RuntimeUpdateManager(root)
            with patch("oblivion.updater._request_json", return_value={"tag_name": "runtime-10"}):
                self.assertIsNone(manager.check_and_stage())
            self.assertFalse(manager.pending_dir.exists())

    def test_skips_release_already_staged(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pending = root / "_OblivionRuntime.pending"
            pending.mkdir()
            (pending / ".release-version").write_text("runtime-11", encoding="utf-8")
            manager = RuntimeUpdateManager(root)
            with patch("oblivion.updater._request_json", return_value={"tag_name": "runtime-11"}):
                self.assertIsNone(manager.check_and_stage())

    def test_rejects_archive_path_traversal(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = root / "unsafe.zip"
            destination = root / "staging"
            with zipfile.ZipFile(archive, "w") as bundle:
                bundle.writestr("../outside.txt", "not allowed")
            with self.assertRaises(RuntimeUpdateError):
                _extract_safely(archive, destination)
            self.assertFalse((root / "outside.txt").exists())

    def test_requires_runtime_executable_in_archive(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = root / "incomplete.zip"
            destination = root / "staging"
            with zipfile.ZipFile(archive, "w") as bundle:
                bundle.writestr("readme.txt", "incomplete")
            with self.assertRaises(RuntimeUpdateError):
                _extract_safely(archive, destination)


if __name__ == "__main__":
    unittest.main()
