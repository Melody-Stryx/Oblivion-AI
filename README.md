# Oblivion AI

A Windows-first, resource-aware AI companion. The desktop application combines a local conversational companion, encrypted persistent conversation memory, system monitoring, foreground-app awareness, optional screen observation, and adaptive model routing.

## Download

The latest GitHub release provides **Oblivion.exe**. Place it in a writable folder and run it. The launcher downloads and updates the runtime beside itself. Keep `Oblivion.exe`, `.env`, and `_OblivionRuntime` together.

## First run: local AI

Install [Ollama](https://ollama.com/) and pull a vision-capable chat model:

```powershell
ollama pull qwen2.5vl:7b
```

On first launch, Oblivion creates its `.env` configuration automatically. If an older configuration already exists, the launcher fills in missing or blank defaults without overwriting your other settings. The default model is configured for both conversation and screen analysis. Set `OBLIVION_CHAT_MODEL` separately only if you want a different local chat model.

Conversation memory is stored locally in SQLite. Message content is encrypted with Fernet; the encryption key is stored using the operating-system credential store through Python keyring. If secure key storage is unavailable, the application refuses to silently fall back to plaintext memory. Cloud inference is optional and used only when explicitly configured.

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

Run tests with `python -m unittest discover -s tests`.

## Current capabilities

- Conversational desktop interface with a persistent Oblivion identity.
- Encrypted local conversation history, independent of the model provider.
- Local Ollama chat and vision model support; optional OpenAI-compatible cloud endpoint.
- CPU, RAM, GPU and VRAM telemetry.
- Windows foreground-app and fullscreen detection.
- Opt-in screen snapshots, captured only when analysis is due. Images are not saved to disk.
- Adaptive routing and protective suspension under high resource pressure.

## Current limitations

This is an early companion foundation, not the finished autonomous system. Voice, always-on listening, proactive contextual behaviour, learned resource prediction, frame-time telemetry, application-specific game integrations, a character/avatar and independent model training are not implemented yet.

Screen observation is OFF by default. Pause it before opening sensitive content. Private-window exclusion is not implemented yet. A model request already in progress cannot be guaranteed to stop instantly if a game launches. Zero performance impact must be validated on the target PC.
