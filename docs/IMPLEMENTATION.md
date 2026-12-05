# Implementation plan

## First target: reliable, resource-conscious chat

Target machine: Windows 11, Intel Core i9-14900HX, 64 GB RAM, NVIDIA RTX 4090 Laptop GPU with 16 GB VRAM.

### Current architecture

- Single-file browser client in `index.html`; no framework, build step or runtime installation.
- PowerShell installer downloads the page from GitHub and opens it in the default browser.
- Hosted inference through Cloudflare Workers AI. The computer does not load a local language model or CUDA runtime.
- Model: `@cf/openai/gpt-oss-20b`, using low reasoning effort, streaming output and a 512-token response ceiling.
- Worker endpoint: `https://oblivion-chat-api.melodystryx.workers.dev`.
- Conversation history is stored locally in browser localStorage.
- The Worker adds its own system instruction; the client may send only user and assistant messages.
- The Worker limits message count and input size, and applies per-IP and approximate per-Cloudflare-location rate limits.
- The model provider is behind a simple HTTP boundary so a local llama.cpp backend can replace it later.

### User experience

- One PowerShell command downloads and opens Oblivion.
- No Python, Git, Ollama, local model download, API key, .NET runtime or manual model configuration.
- The app opens directly into a chat page in the default browser.
- Responses stream into the conversation. The user can stop generation.
- Conversation history is saved locally in the browser.
- Network and service errors are shown in the chat instead of crashing the app.

### Resource policy

- No local LLM, CUDA runtime, background agent, screen capture, or autonomous process in this first version.
- Inference happens remotely, so the RTX 4090 is not occupied by Oblivion.
- The browser client is a static HTML/CSS/JavaScript page with no framework dependencies.
- Bound the history sent to the model and the maximum response length.
- Keep provider credentials out of the client.

### Hosted inference cost and limits

The selected model's published Workers AI price is currently $0.20 per million input tokens and $0.30 per million output tokens. Cloudflare account billing and free allowances apply according to the account's plan and current terms. The Worker has conservative rate limits and request-size limits; these are abuse controls, not a guarantee of a fixed monthly bill. The Worker endpoint is publicly reachable and rate-limited, but is not yet protected by user authentication. Add proper authentication before broader distribution.

### Acceptance checks

Do not mark the first checklist item complete until the application has been opened and used on the target Windows machine. Verify:

1. The single PowerShell command downloads and opens the chat page.
2. The page opens without developer tools or manual configuration.
3. The service health check succeeds.
4. A real user message receives a streamed model response.
5. Stop generation works.
6. The browser remains responsive and local resource use stays modest.
7. Conversation history survives closing and reopening the page.
8. Network and service errors do not break the page or corrupt history.

Automated checks and a successful direct model request are necessary, but do not replace testing on the target laptop.
