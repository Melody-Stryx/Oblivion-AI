import tempfile
import unittest
from pathlib import Path

from oblivion.memory import EncryptedMemory
from oblivion.self_tuning import SelfTuner


class SelfTuningTests(unittest.TestCase):
    def make_tuner(self, folder):
        memory = EncryptedMemory(Path(folder) / "memory.sqlite3")
        return memory, SelfTuner(memory)

    def test_trial_is_live_bounded_and_promoted_after_measured_improvement(self):
        with tempfile.TemporaryDirectory() as folder:
            memory, tuner = self.make_tuner(folder)
            change = tuner.propose(
                "game_interval", 3.0, "Reduce analysis overhead during gameplay.",
                "Measured GPU contention during the previous session.", 100.0,
            )
            self.assertEqual((change.previous, change.current), (2.5, 3.0))
            self.assertEqual(tuner.current("game_interval"), 3.0)
            for _ in range(4):
                self.assertIsNone(tuner.record_trial_sample(105.0))
            self.assertTrue(tuner.record_trial_sample(105.0))
            self.assertEqual(tuner.current("game_interval"), 3.0)
            self.assertIsNone(tuner.pending)

    def test_trial_rolls_back_when_no_improvement_is_measured(self):
        with tempfile.TemporaryDirectory() as folder:
            _, tuner = self.make_tuner(folder)
            tuner.propose("normal_interval", 3.0, "Reduce background load.",
                          "CPU pressure observed.", 100.0)
            for _ in range(4):
                tuner.record_trial_sample(100.0)
            self.assertFalse(tuner.record_trial_sample(99.0))
            self.assertEqual(tuner.current("normal_interval"), 2.5)

    def test_rejects_unbounded_protected_and_unmeasured_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            _, tuner = self.make_tuner(folder)
            with self.assertRaises(ValueError):
                tuner.propose("game_interval", 100.0, "reason", "evidence", 100.0)
            with self.assertRaises(ValueError):
                tuner.propose("identity_core", 2.0, "reason", "evidence", 100.0)
            with self.assertRaises(ValueError):
                tuner.propose("game_interval", 3.0, "", "evidence", 100.0)
            with self.assertRaises(ValueError):
                tuner.propose("game_interval", 3.0, "reason", "", 100.0)

    def test_only_one_trial_runs_and_can_be_cancelled(self):
        with tempfile.TemporaryDirectory() as folder:
            _, tuner = self.make_tuner(folder)
            tuner.propose("analysis_cooldown", 3.0, "Reduce load.", "Measured load.", 100.0)
            with self.assertRaises(RuntimeError):
                tuner.propose("normal_interval", 3.0, "reason", "evidence", 100.0)
            change = tuner.rollback()
            self.assertEqual(change.current, 2.5)
            self.assertEqual(tuner.current("analysis_cooldown"), 2.5)


if __name__ == "__main__":
    unittest.main()
