# Implementation plan

## Product constraint

The first release must be usable by a non-technical user immediately after installing it.

- One Windows download and a normal installer.
- No separate Python, CUDA Toolkit, Git, Ollama, model runner, API account, API key, terminal command or manual configuration.
- Bundle the application, compatible inference runtime and selected model in the release package.
- First launch opens directly into a working chat. Hardware detection and safe defaults happen automatically.
- Internet is not required for normal conversation after installation.
- Do not put private provider credentials in the desktop application.

## First milestone: reliable, resource-conscious chat

Target hardware: Windows 11, Intel Core i9-14900HX, 64 GB RAM, NVIDIA RTX 4090 Laptop GPU with 16 GB VRAM.

### Runtime

- Use a bundled llama.cpp-based GGUF inference runtime with a CUDA build compatible with the target NVIDIA driver.
- Keep the runtime inside the application package. Do not depend on a separately installed runtime.
- Start by evaluating the existing Qwen3-14B Q4_K_M model. Do not assume it is the final choice until it passes quality, memory and speed tests.
- Keep model loading lazy: load when the chat starts and release resources cleanly on exit.
- Detect available VRAM and system RAM at startup. Select a safe GPU offload level rather than blindly offloading every layer.
- Prefer GPU inference while preserving a meaningful VRAM reserve for Windows, the display and other applications.
- Bound CPU thread usage; do not occupy every logical processor.
- Begin with an 8,192-token context and a bounded response length. Avoid silently increasing context and memory use.
- Expose only a small number of understandable settings. Automatic defaults must work without touching them.

### Initial resource policy

These are starting targets to measure and tune, not claims of guaranteed usage:

- Preserve approximately 4 GB of VRAM where feasible.
- Preserve system responsiveness by limiting inference CPU threads to a measured subset of available physical cores.
- Avoid background generation, speculative agents, screen capture and vision models in this milestone.
- Do not load duplicate model instances.
- Stop generation promptly when requested and release temporary generation state.
- Report actual model memory, VRAM use, RAM use, CPU use and generation speed in diagnostic logs.

If the 14B model cannot meet the resource and responsiveness targets reliably, benchmark a smaller quantized model and choose the best quality-to-resource trade-off. Do not sacrifice conversational quality merely to claim lower resource use.

### Installer and first launch

- Build a signed or clearly attributable Windows installer when release infrastructure is ready.
- Bundle the application, runtime libraries and chosen model. Do not make the user download components separately.
- Detect unsupported hardware and explain the limitation in plain language.
- Verify bundled files before launch and provide a useful recovery path if installation is incomplete.
- Store user data and settings separately from application binaries so updates do not erase conversations.
- No telemetry or remote service is required for local chat.

### Acceptance tests

The milestone is complete only when a clean Windows installation can:

1. Install from the single release package without developer tools.
2. Launch without asking for model paths, API credentials or runtime setup.
3. Start a conversation offline.
4. Stream coherent responses and stop generation on demand.
5. Remain responsive during inference.
6. Stay within measured memory and CPU targets on the target laptop.
7. Close and reopen without losing conversations.
8. Recover cleanly from a failed model load without corrupting user data.

Record model version, quantization, runtime version, hardware measurements, tokens per second, and test prompts for every benchmark.