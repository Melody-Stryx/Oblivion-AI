# Oblivion

Oblivion is a local-first desktop AI chat application for Windows. The first milestone is a dependable ChatGPT-style interface backed by a local GGUF model.

## Principles

- Local inference and local semantic retrieval. No account, API key, subscription, or cloud inference service is required.
- The application, chat model weights, and embedding model are stored separately.
- Conversation history and semantic indexes are stored locally in SQLite.
- Streaming, cancellation, and context budgeting are core functionality.
- Optional capabilities are added only after the core chat experience is reliable.

## Current scope

The application includes a desktop chat window, llama.cpp inference, local conversation storage, streaming generation, stop generation, model management, hybrid episodic memory, and the first persistent Oblivion Core foundation. Conversations can be renamed and are listed with their latest-message timestamps. The core stores model-independent identity, a factual self-model, persistent goals, and recorded experiences in the existing local SQLite database. Its identity survives model changes. Memory combines SQLite FTS5/BM25 lexical retrieval with semantic embeddings from the local FastEmbed model `BAAI/bge-small-en-v1.5`. Embeddings are generated locally, persisted per message, and reused. The embedding model is downloaded to `%LOCALAPPDATA%\\Oblivion\\embedding-models` on first semantic retrieval; if it is unavailable, memory falls back to lexical search and chat continues. Existing history is indexed incrementally in batches. Retrieved excerpts are supplied as historical context with their conversation title and timestamp.

Automatic fact extraction, web research, voice, screen observation, autonomous agents, and self-modification are not implemented yet.

## Requirements

- Windows 10/11, 64-bit
- Python 3.11
- A GGUF chat/instruct model compatible with llama.cpp
- Enough RAM/VRAM for the selected model and context size

## Setup

On Windows, double-click `Launch Oblivion.bat`. At startup, the launcher checks the GitHub `main` branch and downloads the latest application source when a newer commit is available. Updates preserve the local virtual environment, model weights, and user data. If GitHub is unavailable, the launcher continues with the installed version. It then installs Python 3.11 if needed, creates the virtual environment, installs the application and CUDA inference engine, and starts Oblivion.

Open **Models** in the application to see, import, download, and switch local GGUF models. Model weights remain outside Git in `models/`. No cloud inference, API keys or provider accounts are used.

## Data

Application settings, conversation history, and the embedding-model cache live under `%LOCALAPPDATA%\\Oblivion`. Removing or updating the application must not delete conversations or model files.

## Development

```powershell
pip install -e ".[dev]"
pytest
```

The project is being rebuilt in verified stages. The acceptance criterion for the first stage is a repeatable local chat session: load a selected model, send a message, receive streamed text, stop generation, close and reopen the app, and retain the conversation.
