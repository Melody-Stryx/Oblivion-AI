"""Lightweight, privacy-conscious telemetry for Oblivion's persistent runtime."""
from __future__ import annotations

import time
from typing import Any

import psutil


_GIB = 1024 ** 3


class RuntimeMonitor:
    """Collect bounded system, process, and NVIDIA telemetry without model inference."""

    def __init__(self, *, process_limit: int = 8) -> None:
        self.process_limit = max(1, min(20, int(process_limit)))
        self._nvml = None
        self._gpu_handles: list[Any] = []
        self._gpu_error: str | None = None
        self._last_processes: dict[int, psutil.Process] = {}
        # Prime non-blocking CPU counters; the first reading is otherwise meaningless.
        psutil.cpu_percent(interval=None)
        self._prime_process_counters()
        self._initialise_gpu()

    def _prime_process_counters(self) -> None:
        current: dict[int, psutil.Process] = {}
        for process in psutil.process_iter(["pid"]):
            try:
                process.cpu_percent(interval=None)
                current[process.info["pid"]] = process
            except (psutil.Error, OSError, KeyError):
                continue
        self._last_processes = current

    def _initialise_gpu(self) -> None:
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._gpu_handles = [
                pynvml.nvmlDeviceGetHandleByIndex(index)
                for index in range(pynvml.nvmlDeviceGetCount())
            ]
        except Exception as exc:
            # Missing drivers, unsupported devices, and WDDM limitations must not
            # prevent the supervisor or CPU-only installations from operating.
            self._nvml = None
            self._gpu_handles = []
            self._gpu_error = f"{type(exc).__name__}: {exc}"[:240]

    @staticmethod
    def _safe_process_record(process: psutil.Process) -> dict[str, Any] | None:
        try:
            with process.oneshot():
                name = process.name()
                memory = process.memory_info()
                cpu = process.cpu_percent(interval=None)
                pid = process.pid
                try:
                    command = " ".join(process.cmdline()).casefold()
                except (psutil.Error, OSError):
                    command = ""
            return {
                "pid": int(pid),
                "name": str(name)[:160],
                "cpu_percent": round(max(0.0, float(cpu)), 1),
                "memory_mb": round(memory.rss / (1024 ** 2), 1),
                "_is_oblivion_app": (
                    "oblivion.app" in command
                    or "oblivion\\app.py" in command
                    or "oblivion/app.py" in command
                    or " -m oblivion" in command
                    or "oblivion/__main__.py" in command
                ),
            }
        except (psutil.Error, OSError, ValueError, TypeError):
            return None

    def _read_processes(self) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        records: list[dict[str, Any]] = []
        app_record: dict[str, Any] | None = None
        for process in psutil.process_iter():
            record = self._safe_process_record(process)
            if record is None:
                continue
            if record.pop("_is_oblivion_app"):
                app_record = record
            records.append(record)
        records.sort(key=lambda item: (item["cpu_percent"], item["memory_mb"]), reverse=True)
        return records[: self.process_limit], app_record

    def _read_gpus(self) -> list[dict[str, Any]]:
        if self._nvml is None:
            return []
        results: list[dict[str, Any]] = []
        for index, handle in enumerate(self._gpu_handles):
            item: dict[str, Any] = {"index": index, "name": "NVIDIA GPU"}
            try:
                name = self._nvml.nvmlDeviceGetName(handle)
                item["name"] = name.decode("utf-8", errors="replace") if isinstance(name, bytes) else str(name)
            except Exception as exc:
                item["name_error"] = f"{type(exc).__name__}: {exc}"[:240]
            try:
                utilisation = self._nvml.nvmlDeviceGetUtilizationRates(handle)
                item["utilization_percent"] = float(utilisation.gpu)
                item["memory_utilization_percent"] = float(utilisation.memory)
            except Exception as exc:
                item["utilization_error"] = f"{type(exc).__name__}: {exc}"[:240]
            try:
                memory = self._nvml.nvmlDeviceGetMemoryInfo(handle)
                item["memory_total_gb"] = round(memory.total / _GIB, 2)
                item["memory_used_gb"] = round(memory.used / _GIB, 2)
                item["memory_free_gb"] = round(memory.free / _GIB, 2)
                item["memory_used_percent"] = round(
                    memory.used / memory.total * 100, 1
                ) if memory.total else None
            except Exception as exc:
                item["memory_error"] = f"{type(exc).__name__}: {exc}"[:240]
            results.append(item)
        return results

    def snapshot(self) -> dict[str, Any]:
        """Return one bounded telemetry sample; unavailable metrics remain explicit."""
        captured_at = time.time()
        errors: list[str] = []
        try:
            cpu_percent = float(psutil.cpu_percent(interval=None))
            virtual_memory = psutil.virtual_memory()
            swap = psutil.swap_memory()
        except Exception as exc:
            errors.append(f"system metrics: {type(exc).__name__}: {exc}"[:240])
            cpu_percent = 0.0
            virtual_memory = None
            swap = None

        try:
            processes, app_process = self._read_processes()
        except Exception as exc:
            errors.append(f"process metrics: {type(exc).__name__}: {exc}"[:240])
            processes, app_process = [], None

        try:
            gpus = self._read_gpus()
        except Exception as exc:
            errors.append(f"GPU metrics: {type(exc).__name__}: {exc}"[:240])
            gpus = []

        system: dict[str, Any] = {
            "captured_at": captured_at,
            "cpu_percent": round(max(0.0, cpu_percent), 1),
            "logical_cpu_count": psutil.cpu_count(logical=True),
            "physical_cpu_count": psutil.cpu_count(logical=False),
            "processes": processes,
            "oblivion_desktop": app_process or {"state": "not_detected"},
            "gpus": gpus,
            "gpu_monitoring": {
                "available": self._nvml is not None,
                "device_count": len(self._gpu_handles),
                "error": self._gpu_error,
            },
            "monitor_errors": errors,
        }
        if virtual_memory is not None:
            system["memory"] = {
                "total_gb": round(virtual_memory.total / _GIB, 2),
                "available_gb": round(virtual_memory.available / _GIB, 2),
                "used_percent": round(float(virtual_memory.percent), 1),
            }
        if swap is not None:
            system["swap"] = {
                "total_gb": round(swap.total / _GIB, 2),
                "used_gb": round(swap.used / _GIB, 2),
                "used_percent": round(float(swap.percent), 1),
            }
        return system
