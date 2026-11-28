# Oblivion AI

A Windows-first, resource-aware AI companion. The desktop application combines a local conversational companion, encrypted persistent conversation memory, system monitoring, foreground-app awareness, optional screen observation, and adaptive model routing.

## Download

Download the permanent [Oblivion.exe launcher](https://github.com/Melody-Stryx/Oblivion-AI/releases/download/v0.2.6/Oblivion.exe) once. Keep it in a writable folder. **The launcher itself is not updated or replaced.** Each time it starts, it checks the latest runtime release built from `main` and downloads only the changed application runtime into `_OblivionRuntime`. New fixes and features therefore arrive without downloading a new EXE. Keep `Oblivion.exe`, `.env`, and `_OblivionRuntime` together. Your configuration and local memory remain separate from runtime updates.

## First run: local AI

Oblivion handles local AI setup automatically. On first launch, the launcher checks for Ollama, downloads the official Windows installer if needed, verifies its Authenticode signature, installs it for the current Windows user, starts the local service, and downloads the default vision-capable chat model (`qwen2.5vl:7b`). The launcher displays setup and model-download progress. No administrator installation or manual terminal commands should be needed.

The initial setup downloads several gigabytes and requires an internet connection and sufficient disk space. Later launches reuse the installed Ollama runtime and model. Oblivion also creates its `.env` configuration automatically and repairs missing or blank defaults in older configurations without overwriting custom settings. You can change `OBLIVION_CHAT_MODEL` if you want another local chat model.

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
- Opt-in live microphone input with local Whisper transcription, wake-word activation (\"Oblivion\"), short follow-up conversation windows, and spoken replies through the local Kokoro neural speech engine, with selectable feminine English voices, voice preview, and sultry/measured/crisp delivery presets. The first spoken reply downloads the model and voice pack; subsequent speech is generated locally. The model session stays warm between replies and uses a bounded two-thread CPU configuration.
- Live audio is processed locally and transiently; microphone input is not written to disk. Live voice starts enabled by default, with an in-app switch and `OBLIVION_VOICE_ENABLED=false` override.
- CPU, RAM, GPU and VRAM telemetry.
- Windows foreground-app and fullscreen detection.
- Opt-in screen snapshots, captured only when analysis is due. Images are not saved to disk.
- Adaptive routing and protective suspension under high resource pressure.

## Current limitations

This is an early companion foundation, not the finished autonomous system. Wake-word voice interaction is an initial implementation. The speech model downloads on first use, CPU-based transcription is used to avoid fragile CUDA runtime dependencies, and recognition latency and resource impact still need validation on the target PC. Far-field noise handling, interruption/barge-in, richer neural voice options fine-grained voice shaping and advanced conversational turn-taking remain future work. Kokoro's local inference engine and model weights are MIT and Apache-2.0 licensed respectively. Proactive contextual behaviour, learned resource prediction, frame-time telemetry, application-specific game integrations, a character/avatar and independent model training are also not implemented yet.

Screen observation is OFF by default. Pause it before opening sensitive content. Private-window exclusion is not implemented yet. A model request already in progress cannot be guaranteed to stop instantly if a game launches. Zero performance impact must be validated on the target PC.
