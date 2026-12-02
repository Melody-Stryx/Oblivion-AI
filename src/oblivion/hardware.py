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
    vram_free_gb: float = 0.0

    @property
    def summary(self) -> str:
        gpu = (
            f"{self.gpu} ({self.vram_gb:.1f} GB VRAM, {self.vram_free_gb:.1f} GB free)"
            if self.gpu else "No NVIDIA GPU detected"
        )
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
    vram_free_gb = 0.0
    vram_free_gb = 0.0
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
            candidates.append((int(memory.total), int(memory.free), str(name)))
        if candidates:
            total, free, gpu_name = max(candidates, key=lambda item: item[0])
            vram_gb = total / (1024 ** 3)
            vram_free_gb = free / (1024 ** 3)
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
        vram_free_gb=round(vram_free_gb, 2),
        vram_free_gb=round(vram_free_gb, 2),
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


@dataclass(frozen=True, slots=True)
class ModelTarget:
    repo_id: str
    filename: str
    context_size: int
    minimum_free_vram_gb: float
    reason: str


def recommended_model_targets(profile: HardwareProfile) -> list[ModelTarget]:
    """Rank current GGUF choices by quality-per-memory for this machine.

    Free VRAM is used when NVML can report it. A small reserve is kept for the
    CUDA context, KV cache, and the desktop rather than filling the card with
    model weights alone.
    """
    available = profile.vram_free_gb or profile.vram_gb
    targets: list[ModelTarget] = []
    if available >= 20.0:
        targets.append(ModelTarget(
            "unsloth/Qwen3.8-27B-GGUF",
            "Qwen3.8-27B-Q4_K_M.gguf",
            8192, 20.0,
            "27B Q4 model fits with runtime headroom on larger GPUs",
        ))
    if available >= 14.0 and profile.ram_gb >= 24.0:
        targets.append(ModelTarget(
            "ggml-org/gpt-oss-20b-GGUF",
            "gpt-oss-20b-MXFP4.gguf",
            8192, 14.0,
            "21B mixture-of-experts model with 12.1 GB MXFP4 weights",
        ))
    if available >= 7.0 or profile.ram_gb >= 16.0:
        targets.append(ModelTarget(
            "SoAIHQ/Qwen3.5-9B-GGUF",
            "Qwen3.5-9B-Q4_K_M.gguf",
            8192, 5.8,
            "9B Q4 model with a strong quality-to-memory ratio",
        ))
    targets.append(ModelTarget(
        "Qwen/Qwen3-4B-GGUF",
        "Qwen3-4B-Q4_K_M.gguf",
        4096, 0.0,
        "small compatibility fallback",
    ))
    return targets


@dataclass(frozen=True, slots=True)
class ModelTarget:
    repo_id: str
    filename: str
    context_size: int
    minimum_free_vram_gb: float
    reason: str


def recommended_model_targets(profile: HardwareProfile) -> list[ModelTarget]:
    """Rank current GGUF choices by quality-per-memory for this machine."""
    available = profile.vram_free_gb or profile.vram_gb
    targets: list[ModelTarget] = []
    if available >= 20.0:
        targets.append(ModelTarget(
            "unsloth/Qwen3.8-27B-GGUF", "Qwen3.8-27B-Q4_K_M.gguf",
            8192, 20.0, "27B Q4 model with runtime headroom",
        ))
    if available >= 14.0 and profile.ram_gb >= 24.0:
        targets.append(ModelTarget(
            "ggml-org/gpt-oss-20b-GGUF", "gpt-oss-20b-MXFP4.gguf",
            8192, 14.0, "21B mixture-of-experts model with 12.1 GB MXFP4 weights",
        ))
    if available >= 7.0 or profile.ram_gb >= 16.0:
        targets.append(ModelTarget(
            "SoAIHQ/Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q4_K_M.gguf",
            8192, 5.8, "9B Q4 model with a strong quality-to-memory ratio",
        ))
    targets.append(ModelTarget(
        "Qwen/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf",
        4096, 0.0, "small compatibility fallback",
    ))
    return targets
