# Oblivion AI

A Windows-first, resource-aware desktop AI companion. This is the first working foundation: live system monitoring, foreground-app awareness, optional screen observation, and model routing that protects the user's active workload.

## Design priority

**The user's activity takes precedence over Oblivion.** The resource controller is independent of the model and can defer or suspend analysis. It uses conservative thresholds, not a fixed GPU allocation. Screen capture and AI observation are opt-in.

## First prototype

- PySide6 desktop dashboard with live CPU, RAM, GPU and VRAM telemetry.
- Foreground application detection on Windows.
- Optional low-frequency screen capture.
- Local Ollama vision/chat support.
- Optional OpenAI-compatible remote endpoint.
- Adaptive routing: local inference when headroom is available, remote inference when local resources are pressured, and pause when the machine is under critical load.
- No autonomous input or control of games/apps.

## Requirements

- Windows 10/11
- Python 3.11+
- NVIDIA driver (GPU telemetry is optional; requires NVML)
- Ollama for local inference (optional)
- A vision-capable model in Ollama, for example `llava` or another model that accepts images

## Run

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
Copy-Item .env.example .env
python -m oblivion
```

Set `OBLIVION_OLLAMA_MODEL` to a vision-capable Ollama model. For remote fallback, configure `OBLIVION_CLOUD_BASE_URL`, `OBLIVION_CLOUD_MODEL`, and `OBLIVION_CLOUD_API_KEY` in the environment or `.env`. The cloud endpoint must support OpenAI-compatible chat completions with image input.

## Safety behaviour

- Observation is off until explicitly started.
- When a demanding foreground app/game is detected, capture frequency drops and local inference is avoided when GPU headroom is low.
- Critical CPU, memory, or GPU pressure pauses analysis.
- The prototype never sends screenshots to a remote service unless cloud fallback is configured and enabled.
- It does not read private windows selectively yet; use the pause button before opening sensitive material.

## Current limitations

This is an initial prototype, not a finished autonomous companion. It does not yet have persistent memory, voice, application-specific game integrations, frame-time telemetry, or fine-grained per-process GPU accounting. Those should be added only after the monitoring and resource policy are tested on the target PC.
