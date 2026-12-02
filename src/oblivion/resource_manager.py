from __future__ import annotations

import ctypes
import platform
from ctypes import wintypes
from dataclasses import dataclass

import psutil


@dataclass(frozen=True)
class ResourceSnapshot:
    cpu_percent: float
    ram_percent: float
    ram_available_gb: float
    gpu_util_percent: float | None
    gpu_memory_percent: float | None
    foreground_process: str
    foreground_title: str
    fullscreen: bool
    game_like: bool


@dataclass(frozen=True)
class ResourceDecision:
    mode: str
    reason: str
    capture_interval: float
    analysis_cooldown: float


class GpuProbe:
    def __init__(self) -> None:
        self._nvml = None
        self._handle = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            pass

    def read(self) -> tuple[float | None, float | None]:
        if not self._nvml or self._handle is None:
            return None, None
        try:
            util = self._nvml.nvmlDeviceGetUtilizationRates(self._handle)
            memory = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
            return float(util.gpu), float(memory.used / memory.total * 100) if memory.total else 0.0
        except Exception:
            return None, None


class ForegroundProbe:
    def read(self) -> tuple[str, str, bool]:
        if platform.system() != "Windows":
            return "unknown", "", False
        try:
            user32 = ctypes.windll.user32
            hwnd = user32.GetForegroundWindow()
            if not hwnd:
                return "unknown", "", False
            length = user32.GetWindowTextLengthW(hwnd)
            title = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, title, length + 1)
            pid = wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            try:
                process = psutil.Process(pid.value).name()
            except (psutil.Error, OSError):
                process = "unknown"
            rect = wintypes.RECT()
            user32.GetWindowRect(hwnd, ctypes.byref(rect))
            width, height = max(0, rect.right - rect.left), max(0, rect.bottom - rect.top)
            sw, sh = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
            fullscreen = sw > 0 and sh > 0 and width >= sw - 2 and height >= sh - 2
            return process, title.value, fullscreen
        except Exception:
            return "unknown", "", False


class ResourceManager:
    GAME_NAMES = {
        "eldenring.exe", "cyberpunk2077.exe", "witcher3.exe", "bg3.exe",
        "helldivers2.exe", "warframe.x64.exe", "dota2.exe", "cs2.exe",
        "valorant-win64-shipping.exe", "fortniteclient-win64-shipping.exe",
        "overwatch.exe", "r5apex.exe", "rocketleague.exe", "gta5.exe",
        "starfield.exe", "reddeadredemption2.exe",
    }

    def __init__(self) -> None:
        self.gpu = GpuProbe()
        self.foreground = ForegroundProbe()

    def snapshot(self) -> ResourceSnapshot:
        vm = psutil.virtual_memory()
        gpu_util, gpu_mem = self.gpu.read()
        process, title, fullscreen = self.foreground.read()
        game_like = process.lower() in self.GAME_NAMES or (
            fullscreen and process.lower() not in {
                "explorer.exe", "applicationframehost.exe", "dwm.exe"
            }
        )
        return ResourceSnapshot(
            float(psutil.cpu_percent(interval=None)), float(vm.percent),
            vm.available / (1024 ** 3), gpu_util, gpu_mem,
            process, title, fullscreen, game_like,
        )

    @staticmethod
    def decide(snapshot: ResourceSnapshot) -> ResourceDecision:
        critical = (
            snapshot.cpu_percent >= 92 or snapshot.ram_percent >= 94
            or snapshot.ram_available_gb < 2.0
            or (snapshot.gpu_memory_percent is not None and snapshot.gpu_memory_percent >= 96)
        )
        if critical:
            return ResourceDecision("paused", "Critical system resource pressure", 12.0, 60.0)
        gpu_hot = (
            snapshot.gpu_util_percent is not None and snapshot.gpu_util_percent >= 85
        ) or (
            snapshot.gpu_memory_percent is not None and snapshot.gpu_memory_percent >= 88
        )
        system_busy = snapshot.cpu_percent >= 82 or snapshot.ram_percent >= 90
        if snapshot.game_like or gpu_hot or system_busy:
            return ResourceDecision(
                "defer", "Reducing observation to protect the foreground workload",
                8.0 if snapshot.game_like else 5.0, 8.0 if snapshot.game_like else 5.0,
            )
        return ResourceDecision("local", "Sufficient system headroom", 3.5, 3.5)
