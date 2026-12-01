import tempfile
import time
import unittest
from pathlib import Path

from oblivion.maintenance import SelfMaintenanceManager
from oblivion.self_modification import SelfModificationManager


class SelfMaintenanceTests(unittest.TestCase):
    def make_manager(self, folder):
        base = Path(folder)
        root = base / "install"
        data = base / "data"
        package = root / "src" / "oblivion"
        package.mkdir(parents=True)
        data.mkdir()
        modifier = SelfModificationManager(root, data)
        return root, data, SelfMaintenanceManager(root, data, modifier)

    def test_only_exact_unreferenced_duplicate_is_eligible_for_deletion(self):
        with tempfile.TemporaryDirectory() as folder:
            root, data, manager = self.make_manager(folder)
            source = "VALUE = 42\n"
            (root / "src/oblivion/alpha.py").write_text(source, encoding="utf-8")
            (root / "src/oblivion/beta.py").write_text(source, encoding="utf-8")
            orphaned, redundant, scanned = manager.audit_source()
            self.assertEqual(scanned, 2)
            self.assertEqual(orphaned, ["src/oblivion/alpha.py", "src/oblivion/beta.py"])
            self.assertEqual(redundant, ["src/oblivion/beta.py"])
            report = manager.run()
            self.assertEqual(report.redundant_files_removed, ("src/oblivion/beta.py",))
            self.assertTrue((root / "src/oblivion/alpha.py").is_file())
            self.assertFalse((root / "src/oblivion/beta.py").exists())
            backups = list((data / "self_modifications/backups").glob("*.deleted.bak"))
            self.assertEqual(len(backups), 1)

    def test_referenced_module_is_not_an_orphan(self):
        with tempfile.TemporaryDirectory() as folder:
            root, _data, manager = self.make_manager(folder)
            (root / "src/oblivion/core.py").write_text("VALUE = 1\n", encoding="utf-8")
            (root / "src/oblivion/consumer.py").write_text(
                "from .core import VALUE\nprint(VALUE)\n", encoding="utf-8"
            )
            orphaned, redundant, _ = manager.audit_source()
            self.assertNotIn("src/oblivion/core.py", orphaned)
            self.assertEqual(redundant, [])

    def test_dynamic_imports_disable_automatic_orphan_classification(self):
        with tempfile.TemporaryDirectory() as folder:
            root, _data, manager = self.make_manager(folder)
            (root / "src/oblivion/feature.py").write_text("VALUE = 1\n", encoding="utf-8")
            (root / "src/oblivion/loader.py").write_text(
                "import importlib\nmodule = importlib.import_module(name)\n", encoding="utf-8"
            )
            orphaned, redundant, _ = manager.audit_source()
            self.assertEqual(orphaned, [])
            self.assertEqual(redundant, [])

    def test_stale_update_temp_directory_is_removed_but_recent_one_is_kept(self):
        with tempfile.TemporaryDirectory() as folder:
            root, _data, manager = self.make_manager(folder)
            stale = root / ".oblivion-update-old"
            recent = root / ".oblivion-update-new"
            stale.mkdir()
            recent.mkdir()
            old = time.time() - manager.MIN_TEMP_AGE_SECONDS - 10
            import os
            os.utime(stale, (old, old))
            report = manager.run()
            self.assertIn(".oblivion-update-old", report.stale_items_removed)
            self.assertFalse(stale.exists())
            self.assertTrue(recent.exists())


if __name__ == "__main__":
    unittest.main()
