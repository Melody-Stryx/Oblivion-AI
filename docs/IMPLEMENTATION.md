# Implementation plan

## Product constraint

The first working version should be usable immediately, with minimal setup by the user. Internet access is acceptable during this early stage. Offline operation and local inference can come later.

- One Windows download and a normal installer.
- No Python, Git, Ollama, model runner, terminal commands, manual model configuration or API-key entry by the user.
- The desktop app is a lightweight chat client. Model inference initially runs through a hosted API, so it does not consume the laptop's GPU and RAM running a large model.
- Keep the model-provider integration behind a small, replaceable interface. Do not tie Oblivion's identity, memory or conversation format to one provider.
- Provider credentials must stay server-side. Never embed a private API key in the desktop application.
- The app must explain clearly when internet access is unavailable.
- Design the inference layer so a local model can replace the hosted API later without rewriting the chat UI or core conversation logic.

A hosted API without user setup requires a service we operate to hold credentials and relay requests. That introduces hosting and model-usage costs. These costs and the selected provider must be understood before enabling a public service; they must not be hidden or represented as free.

## First milestone: reliable, resource-conscious chat

Target client: Windows 11 on the user's Intel Core i9-14900HX, 64 GB RAM and NVIDIA RTX 4090 Laptop GPU with 16 GB VRAM.

### Chat client

- Build a small Windows desktop app with a clean chat interface.
- Stream responses as they arrive.
- Support stop generation, retry and editing the user's last message.
- Persist conversations locally and reopen them after restarting the app.
- Keep the client responsive; network requests must not block the interface.
- Provide clear connection, timeout and service-error messages.
- Do not start background agents, screen capture, vision or autonomous tasks in this milestone.

### Hosted inference service

- Start with a provider-neutral API adapter and a single hosted model provider.
- Keep provider selection, model name, limits and credentials in server-side configuration.
- Use a server-side proxy so no provider secret is shipped to the desktop client.
- Set sensible limits for input size, output length, request duration and concurrent requests.
- Stream tokens to the client and handle cancellation.
- Add bounded retries for transient failures; never duplicate a completed user request silently.
- Log operational errors without storing conversation content by default.
- Keep the service interface compatible with a future local llama.cpp backend.

### Model selection

- Choose the initial hosted model by testing response quality, latency, reliability and price. Do not select solely by benchmark scores or marketing claims.
- Keep the model configurable on the service, not hard-coded into the client.
- Evaluate the existing Qwen3-14B Q4_K_M model later as a local inference option. It is not required for the first functional prototype.

### Resource policy

- The desktop should use modest CPU, RAM and GPU resources because inference is remote.
- Do not load a local language model or CUDA runtime in the first API-backed build.
- Bound local conversation-history storage and network buffering.
- Measure client CPU and memory use during long conversations.
- Avoid duplicate requests and duplicate model sessions.

### Installation and first launch

- Package the desktop client as a normal Windows installer.
- First launch should open directly into chat without asking the user to install developer tools or configure a model.
- The service endpoint should be preconfigured in the release.
- Do not request an API key from the user.
- Store user data and settings separately from application binaries so updates do not erase conversations.
- Clearly disclose that the early version requires internet and that hosted inference has operating costs.

### Later transition to local/offline inference

- Add a bundled llama.cpp-based GGUF runtime and a suitable quantized model.
- Evaluate Qwen3-14B Q4_K_M on the target RTX 4090 Laptop GPU.
- Detect available VRAM and RAM, select a safe GPU offload level and preserve resources for Windows and other applications.
- Bound CPU thread usage and begin with an 8,192-token context.
- Keep hosted and local inference behind the same interface, allowing a later offline mode without replacing the application.

### Acceptance tests

The first milestone is complete only when a clean Windows installation can:

1. Install from one package without developer tools.
2. Launch directly into a usable chat without API-key or model setup.
3. Connect to the hosted service and stream coherent responses.
4. Stop generation promptly and handle network interruptions cleanly.
5. Remain responsive and use modest local resources during inference.
6. Close and reopen without losing local conversation history.
7. Recover from service errors without corrupting conversation data.
8. Keep provider credentials out of the installed client package.

Record provider/model version, latency, approximate usage cost, client CPU/RAM use, and test prompts for each benchmark.