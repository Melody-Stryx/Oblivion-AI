"""Startup hardware discovery and conservative local-model recommendations."""

from __future__ import annotations

import platform
from dataclasses import dataclass

import psutil


@dataclass(frozen=True, slots=True)
class HardwareProfile:
    cpu: str
    physical_cores: int
    logical_cores: int
    ram_gb: float
    gpu: str
    vram_gb: float

    @property
    def summary(self) -> str:
        gpu = f"{self.gpu} ({self.vram_gb:.1f} GB VRAM)" if self.gpu else "No NVIDIA GPU detected"
        return (
            f"{self.cpu}; {self.physical_cores} physical/{self.logical_cores} logical cores; "
            f"{self.ram_gb:.1f} GB RAM; {gpu}"
        )


def detect_hardware() -> HardwareProfile:
    """Read system specifications without requiring NVIDIA tooling to be present."""
    logical = psutil.cpu_count(logical=True) or 4
    physical = psutil.cpu_count(logical=False) or max(1, logical // 2)
    ram_gb = psutil.virtual_memory().total / (1024 ** 3)
    gpu_name = ""
    vram_gb = 0.0
    try:
        import pynvml

        pynvml.nvmlInit()
        candidates = []
        for index in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="replace")
            candidates.append((int(memory.total), str(name)))
        if candidates:
            total, gpu_name = max(candidates)
            vram_gb = total / (1024 ** 3)
    except Exception:
        # CPU-only operation is a supported fallback.
        pass
    return HardwareProfile(
        cpu=platform.processor() or platform.machine() or "Unknown CPU",
        physical_cores=max(1, int(physical)),
        logical_cores=max(1, int(logical)),
        ram_gb=round(ram_gb, 2),
        gpu=gpu_name,
        vram_gb=round(vram_gb, 2),
    )


def starter_quantization(profile: HardwareProfile) -> str:
    """Choose a modest starter quant; larger upgrades can be benchmarked later."""
    return "Q5_K_M" if profile.vram_gb >= 8.0 and profile.ram_gb >= 16.0 else "Q4_K_M"


def runtime_defaults(profile: HardwareProfile) -> dict[str, int]:
    """Choose safe initial context and CPU thread counts for this machine."""
    threads = max(2, min(16, profile.physical_cores - 2))
    if profile.ram_gb < 16:
        context = 4096
    elif profile.ram_gb >= 32 and profile.vram_gb >= 12:
        context = 16384
    else:
        context = 8192
    return {"threads": threads, "context_size": context}
