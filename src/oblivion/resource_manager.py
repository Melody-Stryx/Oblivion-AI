from __future__ import annotations

import ctypes
from ctypes import wintypes
import platform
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
    mode: str  # local, cloud, defer, paused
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
            self._nvml = None
            self._handle = None

    def read(self) -> tuple[float | None, float | None]:
        if not self._nvml or self._handle is None:
            return None, None
        try:
            util = self._nvml.nvmlDeviceGetUtilizationRates(self._handle)
            memory = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
            used_pct = (memory.used / memory.total * 100) if memory.total else 0.0
            return float(util.gpu), float(used_pct)
        except Exception:
            return None, None


class ForegroundProbe:
    """Small Windows foreground-window probe; safely degrades elsewhere."""

    def read(self) -> tuple[str, str, bool]:
        if platform.system() != "Windows":
            return "unknown", "", False
        try:
            user32 = ctypes.windll.user32
            # Explicit pointer-sized Win32 signatures prevent HWND truncation on 64-bit Windows.
            user32.GetForegroundWindow.restype = wintypes.HWND
            user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
            user32.GetWindowTextLengthW.restype = ctypes.c_int
            user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
            user32.GetWindowTextW.restype = ctypes.c_int
            user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
            user32.GetWindowThreadProcessId.restype = wintypes.DWORD
            user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
            user32.GetWindowRect.restype = wintypes.BOOL
            user32.GetSystemMetrics.argtypes = [ctypes.c_int]
            user32.GetSystemMetrics.restype = ctypes.c_int
            hwnd = user32.GetForegroundWindow()
            if not hwnd:
                return "unknown", "", False

            length = user32.GetWindowTextLengthW(hwnd)
            title_buffer = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, title_buffer, length + 1)

            pid = wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            try:
                process = psutil.Process(pid.value).name()
            except (psutil.Error, OSError):
                process = "unknown"

            rect = wintypes.RECT()
            user32.GetWindowRect(hwnd, ctypes.byref(rect))
            width = max(0, rect.right - rect.left)
            height = max(0, rect.bottom - rect.top)
            screen_w = user32.GetSystemMetrics(0)
            screen_h = user32.GetSystemMetrics(1)
            fullscreen = (
                width >= screen_w - 2 and height >= screen_h - 2
                and screen_w > 0 and screen_h > 0
            )
            return process, title_buffer.value, fullscreen
        except Exception:
            return "unknown", "", False


class ResourceManager:
    def __init__(self) -> None:
        self.gpu = GpuProbe()
        self.foreground = ForegroundProbe()
        self._process_snapshot = self._read_processes()
        self._game_names = {
            "eldenring.exe", "cyberpunk2077.exe", "witcher3.exe",
            "bg3.exe", "helldivers2.exe", "warframe.x64.exe",
            "dota2.exe", "cs2.exe", "valorant-win64-shipping.exe",
            "fortniteclient-win64-shipping.exe", "overwatch.exe",
            "r5apex.exe", "rocketleague.exe", "gta5.exe",
            "starfield.exe", "reddeadredemption2.exe"
        }

    @staticmethod
    def _read_processes() -> dict[int, str]:
        processes = {}
        for process in psutil.process_iter(["pid", "name"]):
            try:
                info = process.info
                processes[int(info["pid"])] = str(info.get("name") or "unknown")
            except (psutil.Error, OSError, TypeError, ValueError):
                continue
        return processes

    def activity_events(self) -> list[str]:
        """Return process start/exit metadata only; never reads input or command lines."""
        current = self._read_processes()
        previous = self._process_snapshot
        started = [f"Started: {name}" for pid, name in current.items() if pid not in previous]
        stopped = [f"Closed: {name}" for pid, name in previous.items() if pid not in current]
        self._process_snapshot = current
        return started + stopped

    def snapshot(self) -> ResourceSnapshot:
        cpu = psutil.cpu_percent(interval=None)
        vm = psutil.virtual_memory()
        gpu_util, gpu_mem = self.gpu.read()
        process, title, fullscreen = self.foreground.read()
        game_like = process.lower() in self._game_names or (
            fullscreen and process.lower() not in {
                "explorer.exe", "applicationframehost.exe", "dwm.exe"
            }
        )
        return ResourceSnapshot(
            cpu_percent=float(cpu),
            ram_percent=float(vm.percent),
            ram_available_gb=vm.available / (1024 ** 3),
            gpu_util_percent=gpu_util,
            gpu_memory_percent=gpu_mem,
            foreground_process=process,
            foreground_title=title,
            fullscreen=fullscreen,
            game_like=game_like,
        )

    @staticmethod
    def decide(
        s: ResourceSnapshot,
        cloud_available: bool,
        normal_interval: float = 2.5,
        game_interval: float = 2.5,
        base_cooldown: float = 2.5,
    ) -> ResourceDecision:
        # Critical pressure always wins, regardless of provider availability.
        critical = (
            s.cpu_percent >= 92
            or s.ram_percent >= 94
            or s.ram_available_gb < 2.0
            or (s.gpu_memory_percent is not None and s.gpu_memory_percent >= 96)
        )
        if critical:
            if cloud_available:
                return ResourceDecision(
                    "cloud", "Critical local resource pressure; offloading inference", 12.0, 60.0
                )
            return ResourceDecision(
                "paused", "Critical resource pressure; no cloud provider configured", 12.0, 60.0
            )

        game = s.game_like
        # GPU compute utilisation is not the same as VRAM pressure. If compute
        # is busy but memory is available, keep the model resident/offloaded and
        # reduce how often background vision runs instead of sending it to cloud.
        vram_pressure = (
            s.gpu_memory_percent is not None and s.gpu_memory_percent >= 90
        )
        system_busy = s.cpu_percent >= 78 or s.ram_percent >= 87
        if system_busy or vram_pressure:
            if cloud_available:
                reason = "System pressure or low VRAM headroom; using remote inference"
                return ResourceDecision("cloud", reason, 8.0, 8.0)
            reason = "Local inference deferred to protect system resources"
            return ResourceDecision("defer", reason, 8.0, 8.0)

        gpu_busy = s.gpu_util_percent is not None and s.gpu_util_percent >= 75
        if game:
            # Capture remains continuous; each completed 2.5-second window is
            # eligible for analysis. Do not silently stretch game summaries.
            return ResourceDecision(
                "local", "Game is active; preserving local inference and 2.5-second summaries",
                game_interval, base_cooldown
            )

        if gpu_busy:
            # Outside games, reduce background inference while preserving the
            # local model when VRAM headroom is available.
            interval = max(normal_interval * 2.0, 8.0)
            cooldown = max(base_cooldown * 2.0, 10.0)
            reason = "GPU compute is busy but VRAM is available; keeping the model on GPU and reducing background inference frequency"
            return ResourceDecision("local", reason, interval, cooldown)

        return ResourceDecision(
            "local", "Local inference has sufficient measured headroom",
            normal_interval, max(normal_interval, base_cooldown)
        )
