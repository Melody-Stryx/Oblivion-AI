# Implementation plan

## First target: reliable, resource-conscious chat

Target machine: Windows 11, Intel Core i9-14900HX, 64 GB RAM, NVIDIA RTX 4090 Laptop GPU with 16 GB VRAM.

### Current architecture

- Windows Presentation Foundation desktop client, published as a self-contained win-x64 executable.
- Hosted inference through Cloudflare Workers AI. The desktop does not load a local language model or CUDA runtime.
- Model: `@cf/openai/gpt-oss-20b`, using low reasoning effort, streaming output and a 512-token response ceiling.
- Worker endpoint: `https://oblivion-chat-api.melodystryx.workers.dev`.
- Local chat history: `%LOCALAPPDATA%\Oblivion\conversation.json`.
- The Worker adds its own system instruction; the client may send only user and assistant messages.
- The Worker limits message count and input size, and applies per-IP and account-wide request rate limits.
- The model provider is behind a simple HTTP boundary so a local llama.cpp backend can replace it later.

### User experience

- One PowerShell command downloads the latest published Windows build from GitHub Releases.
- No Python, Git, Ollama, local model download, API key, or manual model configuration.
- The app opens directly into chat.
- Responses stream into the conversation. The user can stop generation.
- Conversation history is saved locally and restored on the next launch.
- Network and service errors are shown in the chat instead of crashing the app.

### Resource policy

- No local LLM, CUDA runtime, background agent, screen capture, or autonomous process in this first version.
- Inference happens remotely, so the RTX 4090 is not occupied by Oblivion.
- Keep the desktop client lightweight and avoid duplicate requests.
- Bound the history sent to the model and the maximum response length.
- Keep provider credentials out of the desktop executable.

### Hosted inference cost and limits

The selected model's published Workers AI price is currently $0.20 per million input tokens and $0.30 per million output tokens. Cloudflare account billing and free allowances apply according to the account's plan and current terms. The Worker has conservative rate limits and request-size limits; these are abuse controls, not a guarantee of a fixed monthly bill. Recheck pricing before changing models or exposing the service more broadly.

### Build and distribution

- GitHub Actions builds the WPF application on Windows using the .NET 10 SDK.
- Publish self-contained for win-x64 as a single-file executable.
- Each successful main-branch build is packaged as `Oblivion-win-x64.zip` and published as the latest GitHub Release.
- `install.ps1` downloads that release and starts the app.

### Acceptance checks

Do not mark the first checklist item complete until the application has been installed and used on the target Windows machine. Verify:

1. A clean install works with the single PowerShell command.
2. The app opens without developer tools or manual configuration.
3. The service health check succeeds.
4. A real user message receives a streamed model response.
5. Stop generation works.
6. The app remains responsive and uses modest CPU/RAM/GPU resources.
7. Conversation history survives closing and reopening.
8. Network and service errors do not crash the app or corrupt history.

Automated compilation and a passing CI run are necessary, but do not replace testing on the target laptop.
