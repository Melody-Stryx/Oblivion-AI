# Oblivion AI

A Windows-first, resource-aware desktop AI companion. This first build provides live system monitoring, foreground-app awareness, optional screen observation, and adaptive model routing.

## Non-negotiable priority

**Your activity takes precedence over Oblivion.** The resource controller is independent of the model. It defers or pauses work under pressure and avoids local inference when a game or demanding full-screen application is active. The desktop process runs at below-normal CPU scheduling priority.

## First prototype

- PySide6 desktop dashboard with live CPU, RAM, GPU and VRAM telemetry.
- Windows foreground-app and full-screen detection.
- Opt-in screen snapshots, captured only when analysis is due. Images are not saved to disk.
- Local Ollama vision model support.
- Optional OpenAI-compatible remote vision endpoint.
- Adaptive routing: local inference with measured headroom, remote inference under moderate pressure, and suspension under critical pressure.
- No autonomous input or control of games/apps.

## Requirements

- Windows 10/11
- Python 3.11+
- NVIDIA driver and NVML telemetry
- Ollama for local inference (optional if using a configured remote model)
- A vision-capable Ollama model. The starter configuration uses `qwen2.5vl:7b`.

## Run

Install Ollama and download the starter vision model:

```powershell
ollama pull qwen2.5vl:7b
```

Then, from the repository folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
Copy-Item .env.example .env
python -m oblivion
```

Screen observation is OFF by default. Enable it in the app, then press **Start observing**. The initial cadence is approximately 3.5 seconds on an idle desktop and 6 seconds for remote inference while a game/full-screen app is active.

For remote fallback, configure `OBLIVION_CLOUD_BASE_URL`, `OBLIVION_CLOUD_MODEL`, and `OBLIVION_CLOUD_API_KEY` in `.env`. The endpoint must support OpenAI-compatible chat completions with image input. Screenshots are sent remotely only when this is configured and the resource policy selects the cloud route.

Run policy tests after installation:

```powershell
python -m unittest discover -s tests
```

## Safety and limitations

- The resource controller uses measured CPU, RAM, GPU and VRAM pressure plus foreground-app detection. It is rule-based at this stage, not yet a learned predictor.
- Critical resource pressure pauses new analysis. A game/full-screen app routes to cloud if configured; otherwise local inference is deferred.
- The prototype does not yet have persistent memory, voice, application-specific game integrations, frame-time telemetry, or fine-grained per-process GPU accounting.
- A model request already in progress cannot be guaranteed to stop instantly if a game launches. This first build reduces that risk by avoiding local inference while games are active, but **zero performance impact must be validated on the target PC** before treating it as guaranteed.
- Use the pause button before opening sensitive content. Private-window exclusion is not implemented yet.
