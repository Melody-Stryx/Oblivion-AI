# Oblivion AI

A Windows-first, resource-aware AI companion. The desktop application combines a local conversational companion, encrypted persistent conversation memory, system monitoring, foreground-app awareness, optional screen observation, live microphone interaction and local neural speech.

## Download and updates

Download the permanent [Oblivion.exe launcher](https://github.com/Melody-Stryx/Oblivion-AI/releases/download/v0.2.6/Oblivion.exe) once. Keep it in a writable folder. **The launcher itself is not updated or replaced.** Each time it starts, it checks the latest runtime release built from `main` and downloads only the application runtime into `_OblivionRuntime`. New fixes and features arrive without downloading a new EXE.

Keep `Oblivion.exe`, `.env`, and `_OblivionRuntime` together. Your configuration and local memory remain separate from runtime updates. Runtime releases contain application files only; they do not replace the launcher or your personal configuration.

## First run: local AI

Oblivion handles local AI setup automatically. On first launch, the launcher checks for Ollama, downloads the official Windows installer if needed, verifies its Authenticode signature, installs it for the current Windows user, starts the local inference service, and downloads the default multimodal model (`qwen3.5:9b`) for both conversation and screen vision. The model weights stay on this PC and are reused on later launches. Ollama is restricted to the loopback address (`127.0.0.1`): it is an internal process interface, not a phone-streaming or LAN server. Oblivion does not provide phone access or remote-device inference. The launcher displays setup and model-download progress. No administrator installation or manual terminal commands should be needed.

The initial setup downloads the Qwen 3.5 9B model (approximately 6.6–7.6 GB) and requires an internet connection and sufficient disk space. Qwen 3.5 handles text and images, so Oblivion can use the same stronger model for conversation and screen understanding. Later launches reuse the installed Ollama runtime and model. Oblivion also creates its `.env` configuration automatically and repairs missing or blank defaults in older configurations without overwriting custom settings. You can change `OBLIVION_CHAT_MODEL` if you want another local chat model. Existing installations migrate only the former built-in model defaults; custom model selections are preserved. The permanent launcher reads the updated model setting and downloads it on the next launch.

## Voice and live interaction

Live voice is enabled by default. Oblivion listens through the selected microphone, transcribes speech locally with Faster-Whisper, and responds after hearing the wake phrase **"Oblivion"** or during the short follow-up conversation window after a response. The microphone can be disabled using the in-app control or by setting `OBLIVION_VOICE_ENABLED=false`.

Spoken replies use **Kokoro**, a local neural text-to-speech engine. It does not call a paid speech API or send text to a speech-generation service. On first use, Oblivion downloads the Kokoro ONNX model and voice pack to:

```text
%LOCALAPPDATA%\\OblivionAI\\voice
```

The model and voice pack are kept locally for subsequent use and are not included in the application runtime download. An internet connection is required for this first download.

The voice selector currently offers 14 feminine English voices:
- American English: Aoede (default), Heart, Nicole, Kore, Sarah, Alloy, Nova, Jessica, River and Sky.
- British English: Emma, Isabella, Alice and Lily.

The **Test** button previews the selected voice. **Save voice** stores the selection and delivery preset in `.env`. Delivery presets adjust speech speed:
- **Sultry:** 0.92x.
- **Measured:** 1.00x.
- **Crisp:** 1.08x.

These presets currently adjust pacing only. They do not independently change pitch, resonance, breathiness or emotional expression. More detailed voice shaping and adaptive voice preferences are future work. The neural speech engine uses ONNX Runtime's CPU execution provider with a two-thread limit and conservative graph optimization during first-run initialization. Model and voice-embedding setup are reported as separate stages; its model session remains loaded between replies.

Microphone audio is processed locally and transiently. The application does not write microphone recordings to disk. Voice recognition currently uses the Whisper `base` model with CPU int8 inference and two CPU threads. Wake-word detection is currently based on speech transcription, rather than a dedicated low-power wake-word chip/model. Recognition latency, noise handling and performance on the target PC still need real-world validation.

## Personal settings

The desktop interface includes a **Your name** field. Save a name to have Oblivion address you by it; clear the field to remove the configured name. This setting is stored as `OBLIVION_USER_NAME` in `.env`.

Oblivion responds in English by default. It can follow a clearly established language change in the user's latest substantive message. Short greetings, isolated words and ambiguous snippets do not by themselves trigger a language switch. The language instruction is applied independently of the assistant's previous response language, to reduce accidental language drift.

## Learning and live personality

Oblivion now keeps three distinct forms of persistent experience: encrypted conversation history, encrypted experience records, and encrypted knowledge extracted from those experiences. Successful conversations, analysed screen observations, foreground-window changes, and application process start/exit events enter the experience store. Application activity learning has its own toggle and records process/window metadata only; it does not capture keystrokes or command lines. A resource-aware background consolidation pass extracts durable preferences, corrections, project facts and useful knowledge. It uses local Ollama when the machine has headroom and the configured cloud provider when local resources are busy. Extracted items retain a category, confidence estimate and source; low-confidence or unsupported claims are discarded. Learned knowledge is supplied to future conversations independently of the model's temporary context window.

Screen observation starts automatically by default and can be paused at any time. The resource manager controls analysis frequency and offloads screen analysis to cloud inference during high local resource pressure when configured; without cloud credentials, non-urgent work waits. Only the model's textual observation is retained as an experience; raw screenshots are not written to disk. Background learning runs separately from the visible chat response.

### Local performance profile
Local inference is deliberately bounded rather than disabled: chat and vision use a 4,096-token context by default, GPU batches are capped at 128, all available model layers are eligible for GPU offload (`OBLIVION_GPU_LAYERS=-1`), and the model stays resident for 15 minutes by default. Chat output is capped at 384 tokens and vision output at 140. Conversation context is limited to the latest 12 stored turns. Screen snapshots default to 896 pixels wide and JPEG quality 60; observation cadence is about 5 seconds at idle and 8 seconds during games/full-screen workloads. Screen-derived memory consolidation is throttled to once every 2 minutes. Voice recognition uses one CPU inference thread. When GPU compute is busy but VRAM remains available, Oblivion keeps inference local and slows background screen analysis instead of unnecessarily routing to cloud. Cloud/defer routing is reserved for low VRAM headroom or system pressure. During games, local inference stays available but background screen analysis slows down to reduce competition for GPU compute. Ollama is asked to offload all layers it can fit (`num_gpu=-1`), while its scheduler determines the actual fit. This uses VRAM to avoid CPU layer execution where possible; it does not reduce GPU compute utilisation during an individual inference. These defaults reduce image transfer size and redundant background inference while keeping chat, vision, voice, learning and research available. Override them through `.env` if the machine has additional headroom. The optional cloud provider remains a fallback, not a prerequisite.

Four live personality sliders are available in the desktop interface: **Curiosity**, **Initiative**, **Warmth** and **Expressiveness**. Changes are persisted in encrypted local settings and affect the next response immediately. They are behavioural controls, not claims that the underlying model has become conscious or has acquired subjective feelings.

## Privacy and memory

Conversation memory is stored locally in SQLite. Message content is encrypted with Fernet; the encryption key is stored using the operating-system credential store through Python keyring. Conversation turns, observation summaries and extracted knowledge are encrypted before storage. If secure key storage is unavailable, the application refuses to silently fall back to plaintext memory. Cloud inference is optional. Configure the OpenAI-compatible endpoint, model and API key in the desktop app; the API key is stored in the operating-system credential store (Windows Credential Manager via keyring), not in the .env file. When cloud routing is enabled, prompts and the context required for the selected task are sent to that provider.

Screen observation is ON by default and can be paused at any time. Snapshots are captured only when resource-aware analysis is due and are not saved to disk; only the resulting textual observations are retained as encrypted experiences. Private-window exclusion is not implemented yet. Unhandled application exceptions are appended to `%LOCALAPPDATA%\Oblivion\logs\oblivion-crash.log` to make crash reports recoverable.

## Autonomous maintenance

Oblivion runs a background housekeeping pass shortly after startup and then daily, deferring model-assisted review while the PC is busy or a game is running. It audits her own Python package, checks import and configuration references, removes stale updater staging directories, and identifies unreferenced modules. Her local model reviews those candidates against the source, tests, dependencies and documented capabilities. A deletion is accepted only with at least 95% confidence, an explicit finding that no foreseeable feature needs the component, and supporting evidence. Exact duplicate source files can also be retired when static analysis finds no references.

Every source deletion is backed up, recorded in an audit journal, and validated against the test suite; failed validation restores the file automatically. Uncertain candidates are retained. Maintenance reports are kept for 90 days. This is the first autonomous maintenance layer; broader dependency management, model/engine research and measured architecture upgrades are still being developed.

## Current capabilities

- Conversational desktop interface with a persistent Oblivion identity.
- Optional configured user name.
- Encrypted conversation, experience and extracted knowledge memory, independent of the model provider.
- Background learning from conversations, screen observations and permitted application activity, with confidence, source and freshness tracking.
- Live Curiosity, Initiative, Warmth and Expressiveness controls that persist and apply to the next response.
- Continuous screen observation enabled by default, with resource-aware pacing and a pause control.
- Application activity learning for foreground windows and process starts/exits, with a separate privacy toggle and no keylogging.
- Local Ollama chat and vision model support; configurable OpenAI-compatible cloud endpoint with automatic resource-aware offloading.
- Independent web research using public search results and retrieved source pages, with cited findings, automatic lookup for current/latest questions, and low-frequency background research triggered by knowledge gaps identified during conversation learning.
- Background learning can use local or cloud inference according to live resource pressure.
- Opt-in LoRA fine-tuning pipeline with explicit per-example approval and validation-loss acceptance checks.
- Live microphone input, local Whisper transcription, wake-phrase activation and follow-up conversation windows.
- Local Kokoro neural speech with 14 selectable feminine English voices, voice preview and saved delivery presets.
- English-by-default response-language handling, with clear user language changes respected.
- CPU, RAM, GPU and VRAM telemetry.
- Windows foreground-app and fullscreen detection.
- Opt-in screen snapshots, captured only when analysis is due.
- Adaptive routing and protective suspension under high resource pressure.

## Configuration reference

The main settings are stored in the `.env` file beside the launcher.

| Setting | Default | Purpose |
| --- | --- | --- |
| `OBLIVION_OLLAMA_URL` | `http://127.0.0.1:11434` | Loopback-only local Ollama service address; remote/LAN URLs are rejected |
| `OBLIVION_OLLAMA_MODEL` | `qwen3.5:9b` | Local multimodal model used for screen vision |
| `OBLIVION_CHAT_MODEL` | `qwen3.5:9b` | Active local chat model |
| `OBLIVION_USER_NAME` | Empty | Optional name Oblivion uses to address you |
| `OBLIVION_CLOUD_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible cloud endpoint (API key required) |
| `OBLIVION_CLOUD_MODEL` | `gpt-4.1-mini` | Cloud model used for analysis and learning |
| `OBLIVION_CHAT_CLOUD_MODEL` | `gpt-4.1-mini` | Cloud chat model |
| `OBLIVION_CLOUD_API_KEY` | Empty | Cloud API key; entered in the app and stored in OS Credential Manager |
| `OBLIVION_VOICE_ENABLED` | `true` | Enable live microphone interaction |
| `OBLIVION_WHISPER_MODEL` | `base` | Local Whisper transcription model |
| `OBLIVION_VOICE_THRESHOLD` | `450` | Microphone speech-detection threshold |
| `OBLIVION_TTS_VOICE` | `af_aoede` | Selected Kokoro voice ID |
| `OBLIVION_VOICE_STYLE` | `sultry` | Speech pacing preset |

Voice and name settings can be changed in the app; editing `.env` directly is also possible. Preserve your existing `.env` when updating the runtime.

## Source development

Requirements: Windows 10/11 and Python 3.11+.

```powershell
git clone https://github.com/Melody-Stryx/Oblivion-AI.git
cd Oblivion-AI
py -3.11 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
Copy-Item .env.example .env
python -m oblivion
```

Run tests with:

```powershell
python -m unittest discover -s tests -v
```

## Current limitations and roadmap

This is an early companion foundation, not the finished autonomous system. Wake-word voice interaction is an initial implementation. Far-field noise handling, interruption/barge-in, natural multi-turn voice timing, detailed voice-character controls and adaptive learning of voice preferences remain future work. The current delivery presets change speed only.

The web researcher currently uses public DuckDuckGo results and fetches a small number of pages; it is not a full browser agent and does not bypass paywalls. Automatic research triggers on clear recency/current-information cues, and the Research field can be used directly. Model fine-tuning is an explicit opt-in workflow, not continuous live weight updates: prepare a JSONL dataset with an `approved: true` flag on every reviewed example, install the optional training dependencies, and run `scripts/train_adapter.py`. The candidate adapter is retained only if held-out validation loss improves. It is not activated automatically or merged into the Ollama model.

Training is deliberately separate from normal companion use. Install the optional stack with `pip install -e ".[training]"`, then provide at least 20 reviewed examples as JSONL, one object per line, each with `{"approved": true, "prompt": "...", "completion": "..."}`. Run `python scripts/train_adapter.py --dataset reviewed.jsonl --base-model <Hugging-Face-model>`. Training refuses to start while the resource policy detects a busy foreground workload and rejects candidates that fail to improve held-out loss. The accepted LoRA adapter is saved under `training-output/oblivion-adapter`; deployment into Ollama remains a deliberate, separately evaluated step. A model request already in progress cannot be guaranteed to stop instantly if a game launches. Zero performance impact must be validated on the target PC.

## Third-party licenses

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for notices covering Kokoro, Kokoro-ONNX, ONNX Runtime, eSpeak NG and phonemizer. The Kokoro model and voice pack are downloaded separately on first use. Check the upstream model and dependency licenses before redistributing model files or modified application bundles.
