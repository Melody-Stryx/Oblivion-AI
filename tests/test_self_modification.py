import tempfile
import unittest
from pathlib import Path

from oblivion.self_modification import SelfModificationManager


class SelfModificationTests(unittest.TestCase):
    def make_manager(self, folder):
        base = Path(folder)
        root = base / "installation"
        data = base / "data"
        root.mkdir()
        data.mkdir()
        return root, SelfModificationManager(root, data)

    def test_inspects_owned_source_and_returns_hash(self):
        with tempfile.TemporaryDirectory() as folder:
            root, manager = self.make_manager(folder)
            (root / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
            result = manager.inspect("module.py")
            self.assertEqual(result.content, "VALUE = 1\n")
            self.assertEqual(len(result.sha256), 64)
            self.assertIn("module.py", manager.inventory())

    def test_applies_source_change_and_can_restore_previous_version(self):
        with tempfile.TemporaryDirectory() as folder:
            root, manager = self.make_manager(folder)
            target = root / "module.py"
            target.write_text("VALUE = 1\n", encoding="utf-8")
            before = manager.inspect("module.py")
            result = manager.apply_change(
                "module.py", "VALUE = 2\n", reason="Improve the internal calculation.",
                expected_sha256=before.sha256, run_tests=False,
            )
            self.assertTrue(result.applied)
            self.assertTrue(result.validated)
            self.assertTrue(result.requires_restart)
            self.assertEqual(target.read_text(encoding="utf-8"), "VALUE = 2\n")
            restored = manager.restore("module.py", result.backup, "The experiment was not better.")
            self.assertTrue(restored.applied)
            self.assertEqual(target.read_text(encoding="utf-8"), "VALUE = 1\n")

    def test_rejects_stale_edits_and_paths_outside_installation(self):
        with tempfile.TemporaryDirectory() as folder:
            root, manager = self.make_manager(folder)
            target = root / "module.py"
            target.write_text("VALUE = 1\n", encoding="utf-8")
            inspected = manager.inspect("module.py")
            target.write_text("VALUE = 3\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                manager.apply_change(
                    "module.py", "VALUE = 2\n", reason="Stale experiment.",
                    expected_sha256=inspected.sha256, run_tests=False,
                )
            with self.assertRaises(ValueError):
                manager.inspect("../outside.py")
            with self.assertRaises(ValueError):
                manager.inspect(".env")

    def test_invalid_python_is_not_written(self):
        with tempfile.TemporaryDirectory() as folder:
            root, manager = self.make_manager(folder)
            target = root / "module.py"
            target.write_text("VALUE = 1\n", encoding="utf-8")
            inspected = manager.inspect("module.py")
            with self.assertRaises(SyntaxError):
                manager.apply_change(
                    "module.py", "def broken(:\n", reason="Invalid experiment.",
                    expected_sha256=inspected.sha256, run_tests=False,
                )
            self.assertEqual(target.read_text(encoding="utf-8"), "VALUE = 1\n")


if __name__ == "__main__":
    unittest.main()
