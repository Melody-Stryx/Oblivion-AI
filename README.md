# Oblivion

Oblivion is a local-first desktop AI chat application for Windows. The first milestone is deliberately small: a dependable ChatGPT-style interface backed by a local GGUF model.

## Principles

- Local inference by default. No account, API key, subscription, or cloud service is required.
- The application and model weights are separate. Models can be changed without rewriting the application.
- Conversation history is stored locally in SQLite.
- Streaming, cancellation, and context budgeting are core functionality, not later add-ons.
- Optional capabilities are added only after the core chat experience is reliable.

## Current scope

This clean foundation includes a desktop chat window, a llama.cpp adapter, local conversation storage, model-path configuration, streaming generation, stop generation, and automated tests. It does not yet include voice, screen observation, autonomous agents, web research, or self-modification.

## Requirements

- Windows 10/11, 64-bit
- Python 3.11
- A GGUF chat/instruct model compatible with llama.cpp
- Enough RAM/VRAM for the selected model and context size

## Setup

On Windows, double-click `Launch Oblivion.bat`. The launcher installs Python 3.11 automatically if needed, creates the virtual environment, installs the application, downloads the verified JamePeng CUDA 12.6 inference wheel, and creates a root-level `models` directory. If no GGUF is present, it offers to download Qwen3 14B Q4_K_M (approximately 9 GB) from the official Qwen Hugging Face repository. The download is SHA256-verified and saved as `models/Qwen3-14B-Q4_K_M.gguf`. The launcher selects that model automatically; you can also skip the download and choose another GGUF later in Settings.

The current Windows CUDA setup targets NVIDIA RTX 40-series GPUs (including the RTX 4090). The inference engine is configured to offload all model layers to the GPU. Model weights remain outside Git in the root-level `models/` directory. The launcher can download the recommended model, and Settings can select any other local `.gguf` file.

## Data

Application settings and conversation history live under `%LOCALAPPDATA%\\Oblivion`. Source code and model weights are kept separate. Removing or updating the application must not delete conversations or model files.

## Development

```powershell
pip install -e ".[dev]"
pytest
```

The project is being rebuilt in verified stages. The acceptance criterion for the first stage is a repeatable local chat session: load a selected model, send a message, receive streamed text, stop generation, close and reopen the app, and retain the conversation.
