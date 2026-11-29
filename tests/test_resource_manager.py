import unittest

from oblivion.resource_manager import ResourceManager, ResourceSnapshot


def snapshot(**overrides):
    values = {
        "cpu_percent": 20.0,
        "ram_percent": 40.0,
        "ram_available_gb": 30.0,
        "gpu_util_percent": 15.0,
        "gpu_memory_percent": 20.0,
        "foreground_process": "explorer.exe",
        "foreground_title": "Desktop",
        "fullscreen": False,
        "game_like": False,
    }
    values.update(overrides)
    return ResourceSnapshot(**values)


class ResourcePolicyTests(unittest.TestCase):
    def test_idle_machine_uses_local_model(self):
        decision = ResourceManager.decide(snapshot(), cloud_available=False)
        self.assertEqual(decision.mode, "local")
        self.assertLessEqual(decision.analysis_cooldown, 4.0)

    def test_game_keeps_local_model_but_reduces_background_frequency(self):
        decision = ResourceManager.decide(
            snapshot(game_like=True, gpu_memory_percent=55.0), cloud_available=False
        )
        self.assertEqual(decision.mode, "local")
        self.assertGreaterEqual(decision.capture_interval, 8.0)

    def test_game_does_not_require_cloud_when_vram_is_available(self):
        decision = ResourceManager.decide(
            snapshot(game_like=True, gpu_memory_percent=55.0), cloud_available=True
        )
        self.assertEqual(decision.mode, "local")
        self.assertGreaterEqual(decision.analysis_cooldown, 10.0)

    def test_critical_pressure_offloads_to_cloud_when_available(self):
        decision = ResourceManager.decide(
            snapshot(cpu_percent=97.0), cloud_available=True
        )
        self.assertEqual(decision.mode, "cloud")

    def test_critical_pressure_pauses_without_cloud(self):
        decision = ResourceManager.decide(
            snapshot(cpu_percent=97.0), cloud_available=False
        )
        self.assertEqual(decision.mode, "paused")

    def test_high_vram_pressure_routes_away_from_local_gpu(self):
        decision = ResourceManager.decide(
            snapshot(gpu_memory_percent=92.0), cloud_available=True
        )
        self.assertEqual(decision.mode, "cloud")

    def test_high_gpu_compute_with_free_vram_stays_local_and_slows_background_work(self):
        decision = ResourceManager.decide(
            snapshot(gpu_util_percent=95.0, gpu_memory_percent=55.0),
            cloud_available=True,
        )
        self.assertEqual(decision.mode, "local")
        self.assertGreaterEqual(decision.capture_interval, 8.0)
        self.assertIn("VRAM is available", decision.reason)

    def test_high_gpu_compute_without_cloud_does_not_pause_when_vram_is_free(self):
        decision = ResourceManager.decide(
            snapshot(gpu_util_percent=90.0, gpu_memory_percent=60.0),
            cloud_available=False,
        )
        self.assertEqual(decision.mode, "local")


if __name__ == "__main__":
    unittest.main()
