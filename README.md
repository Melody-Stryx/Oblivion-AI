# Oblivion AI

Oblivion is being rebuilt from a clean starting point. The first target is a simple, reliable chatbot that does not consume the computer's GPU or run a local language model.

## First working version

- A lightweight, self-contained chat page opened in your default browser.
- Hosted model inference, so the laptop remains free for other work.
- Streaming responses and a Stop button.
- Conversation history saved locally in the browser.
- No Python, Git, Ollama, model download, API key, or manual model configuration.
- Internet connection required.
- One PowerShell command downloads and opens Oblivion.

The hosted model is Cloudflare Workers AI `@cf/openai/gpt-oss-20b`. Usage is billed to the connected Cloudflare account according to its current Workers AI pricing. The service has request-size and rate limits.

## Install

Run this single command in PowerShell:

```powershell
irm https://raw.githubusercontent.com/Melody-Stryx/Oblivion-AI/main/install.ps1 | iex
```

It downloads `index.html` into your local Programs folder and opens it in your default browser. No developer tools or application runtime are required.

## Development

- [Capability checklist](docs/ROADMAP.md): the single source of feature priorities.
- [Implementation plan](docs/IMPLEMENTATION.md): technical decisions and acceptance tests.
- [Hosted chat service](cloudflare/README.md): backend routes and bindings.
