# Oblivion AI

A Windows-first, resource-aware desktop AI companion. The first build provides live system monitoring, foreground-app awareness, optional screen observation, and adaptive model routing.

## Download

The release provides one launcher: **Oblivion.exe**.

1. Download `Oblivion.exe` from the [latest GitHub release](https://github.com/Melody-Stryx/Oblivion-AI/releases/latest).
2. Place it in a folder where you have write permission.
3. Run it.

The launcher checks GitHub for the latest release. It downloads `Oblivion-runtime.zip` and extracts the application into an `_OblivionRuntime` folder beside the launcher. It then starts Oblivion. On later launches it checks for updates and replaces the runtime when a newer release is available. If GitHub is temporarily unavailable, it starts the already-installed version.

The launcher creates a `.env` configuration file beside itself on first run. It does not overwrite your configuration on later updates. Keep `Oblivion.exe`, `.env`, and `_OblivionRuntime` together in the same folder. Do not run it from a read-only location such as `Program Files` unless permissions have been configured.

## Local AI setup

Oblivion's desktop application is downloaded automatically, but the local AI model is a separate large download and is not bundled into the GitHub release.

For local vision analysis, install [Ollama](https://ollama.com/) and run:

```powershell
ollama pull qwen2.5vl:7b
```

The starter `.env` points to that model. You can edit it to choose another compatible vision model or configure an OpenAI-compatible remote endpoint. Remote screenshots are sent only when cloud credentials are explicitly configured and the resource policy chooses the cloud route.

## Source development

Requirements: Windows 10/11 and Python 3.11+.

```powershell
git clone https://github.com/Melody-Stryx/Oblivion-AI.git
cd Oblivion-AI
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
Copy-Item .env.example .env
python -m oblivion
```

Run resource-policy tests:

```powershell
python -m unittest discover -s tests
```

## Current capabilities

- PySide6 desktop dashboard with CPU, RAM, GPU and VRAM telemetry.
- Windows foreground-app and full-screen detection.
- Opt-in screen snapshots, captured only when analysis is due. Images are not saved to disk.
- Local Ollama vision model support.
- Optional OpenAI-compatible remote vision endpoint.
- Adaptive routing: local inference with measured headroom, remote inference under moderate pressure, and suspension under critical pressure.
- No autonomous input or control of games/apps.

## Safety and limitations

- The resource controller is independent of the model. It uses measured system pressure and foreground-app detection; it is rule-based at this stage, not yet a learned predictor.
- The desktop process runs at below-normal CPU scheduling priority.
- Critical resource pressure pauses new analysis. A game/full-screen app routes to cloud if configured; otherwise local inference is deferred.
- A model request already in progress cannot be guaranteed to stop instantly if a game launches. Zero performance impact must be validated on the target PC.
- The prototype does not yet have persistent memory, voice, application-specific game integrations, frame-time telemetry, or fine-grained per-process GPU accounting.
- Screen observation is OFF by default. Pause it before opening sensitive content. Private-window exclusion is not implemented yet.
