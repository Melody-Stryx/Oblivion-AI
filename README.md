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
- Python 3.11+
- A GGUF chat/instruct model compatible with llama.cpp
- Enough RAM/VRAM for the selected model and context size

## Setup

Install Python 3.11 or newer, clone/download this repository, then double-click `Launch Oblivion.bat`. The launcher creates the virtual environment, installs or refreshes dependencies when `pyproject.toml` changes, and starts the application. You can also run `launch.ps1` from PowerShell.

On first launch, open Settings and select a local `.gguf` model. The model remains on disk and is never copied into the application package. The initial backend uses llama.cpp through `llama-cpp-python`; CPU inference is the baseline. GPU acceleration depends on installing a compatible llama-cpp-python build for the user's hardware.

## Data

Application settings and conversation history live under `%LOCALAPPDATA%\\Oblivion`. Source code and model weights are kept separate. Removing or updating the application must not delete conversations or model files.

## Development

```powershell
pip install -e ".[dev]"
pytest
```

The project is being rebuilt in verified stages. The acceptance criterion for the first stage is a repeatable local chat session: load a selected model, send a message, receive streamed text, stop generation, close and reopen the app, and retain the conversation.
