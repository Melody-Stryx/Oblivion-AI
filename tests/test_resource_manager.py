import ctypes
import unittest
from unittest.mock import patch

from oblivion.resource_manager import ForegroundProbe, ResourceManager, ResourceSnapshot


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
    def test_foreground_probe_uses_pointer_sized_windows_handles(self):
        class ApiFunction:
            def __init__(self, callback):
                self.callback = callback
                self.argtypes = None
                self.restype = None
            def __call__(self, *args):
                return self.callback(*args)

        user32 = type("User32", (), {})()
        user32.GetForegroundWindow = ApiFunction(lambda: 0x123456789)
        user32.GetWindowTextLengthW = ApiFunction(lambda _hwnd: 7)
        user32.GetWindowTextW = ApiFunction(lambda _hwnd, buffer, _length: setattr(buffer, "value", "Warframe") or 8)
        def set_pid(_hwnd, pid):
            pid._obj.value = 1234
            return 1
        user32.GetWindowThreadProcessId = ApiFunction(set_pid)
        def set_rect(_hwnd, rect):
            rect._obj.left = 0
            rect._obj.top = 0
            rect._obj.right = 1920
            rect._obj.bottom = 1080
            return 1
        user32.GetWindowRect = ApiFunction(set_rect)
        user32.GetSystemMetrics = ApiFunction(lambda index: 1920 if index == 0 else 1080)

        with patch("oblivion.resource_manager.platform.system", return_value="Windows"), \
             patch.object(ctypes, "windll", type("Windll", (), {"user32": user32})(), create=True), \
             patch("oblivion.resource_manager.psutil.Process") as process:
            process.return_value.name.return_value = "Warframe.x64.exe"
            result = ForegroundProbe().read()

        self.assertEqual(result, ("Warframe.x64.exe", "Warframe", True))
        self.assertEqual(user32.GetForegroundWindow.restype, ctypes.c_void_p)

    def test_idle_machine_uses_local_model(self):
        decision = ResourceManager.decide(snapshot(), cloud_available=False)
        self.assertEqual(decision.mode, "local")
        self.assertEqual(decision.analysis_cooldown, 2.5)

    def test_game_keeps_local_model_and_uses_2_5_second_summary_windows(self):
        decision = ResourceManager.decide(
            snapshot(game_like=True, gpu_memory_percent=55.0), cloud_available=False
        )
        self.assertEqual(decision.mode, "local")
        self.assertEqual(decision.capture_interval, 2.5)

    def test_game_does_not_require_cloud_when_vram_is_available(self):
        decision = ResourceManager.decide(
            snapshot(game_like=True, gpu_memory_percent=55.0), cloud_available=True
        )
        self.assertEqual(decision.mode, "local")
        self.assertEqual(decision.analysis_cooldown, 2.5)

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
