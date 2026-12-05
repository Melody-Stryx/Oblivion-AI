# Oblivion AI

Oblivion is being rebuilt from a clean starting point. The first target is a simple, reliable Windows chatbot that does not consume the computer's GPU or run a local language model.

## First working version

- Windows desktop chat application.
- Hosted model inference, so the laptop remains free for other work.
- Streaming responses and a Stop button.
- Local conversation history.
- No Python, Ollama, model download, API key or manual model configuration.
- Internet connection required.
- One PowerShell command installs and launches the latest published Windows build.

The current hosted model is Cloudflare Workers AI `@cf/openai/gpt-oss-20b`. Usage is billed to the connected Cloudflare account according to its current Workers AI pricing. The service has request-size and rate limits.

## Install

After the first Windows build has been published, run this single command in PowerShell:

```powershell
irm https://raw.githubusercontent.com/Melody-Stryx/Oblivion-AI/main/install.ps1 | iex
```

The installer downloads the latest Windows release, installs it under your local Programs folder, and starts Oblivion. No developer tools are required.

## Development

- [Capability checklist](docs/ROADMAP.md): the single source of feature priorities.
- [Implementation plan](docs/IMPLEMENTATION.md): technical decisions and acceptance tests.
