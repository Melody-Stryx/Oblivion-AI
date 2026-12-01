# Oblivion

Oblivion is a local-first desktop AI chat application for Windows. The first milestone is deliberately small: a dependable ChatGPT-style interface backed by a local GGUF model.

## Principles

- Local inference by default. No account, API key, subscription, or cloud service is required.
- The application and model weights are separate. Models can be changed without rewriting the application.
- Conversation history is stored locally in SQLite.
- Streaming, cancellation, and context budgeting are core functionality, not later add-ons.
- Optional capabilities are added only after the core chat experience is reliable.

## Current scope

This foundation includes a desktop chat window, a llama.cpp adapter, local conversation storage, ranked full-text retrieval of relevant excerpts from earlier conversations (SQLite FTS5/BM25, with a compatibility fallback), model-path configuration, streaming generation, stop generation, and automated tests. Retrieved memories are inserted as historical context with their conversation title and timestamp. Embedding-based semantic retrieval, automatic fact extraction, web research, voice, screen observation, autonomous agents, and self-modification are not implemented yet.

## Requirements

- Windows 10/11, 64-bit
- Python 3.11
- A GGUF chat/instruct model compatible with llama.cpp
- Enough RAM/VRAM for the selected model and context size

## Setup

On Windows, double-click `Launch Oblivion.bat`. At startup, the launcher checks the GitHub `main` branch and downloads the latest application source when a newer commit is available. Updates preserve the local virtual environment, model weights, and user data. If GitHub is unavailable, the launcher continues with the installed version. It then installs Python 3.11 if needed, creates the virtual environment, installs the application and CUDA inference engine, and starts Oblivion. It creates the root-level `models/` directory but does not download a model automatically.

Open **Models** in the application to:
- See installed local GGUF models.
- Import an existing GGUF file into the model library.
- Discover GGUF files in a public Hugging Face repository.
- Download a selected model with progress, cancellation and resumable partial downloads.
- Switch the active model. The selection is saved between launches.

Model weights remain outside Git in `models/`. No cloud inference, API keys or provider accounts are used.

## Data

Application settings and conversation history live under `%LOCALAPPDATA%\\Oblivion`. Source code and model weights are kept separate. Removing or updating the application must not delete conversations or model files.

## Development

```powershell
pip install -e ".[dev]"
pytest
```

The project is being rebuilt in verified stages. The acceptance criterion for the first stage is a repeatable local chat session: load a selected model, send a message, receive streamed text, stop generation, close and reopen the app, and retain the conversation.
