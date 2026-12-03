# Oblivion

Oblivion is a local-first desktop AI chat application for Windows. The first milestone is a dependable ChatGPT-style interface backed by a local GGUF model.

## Principles

- Local inference and local semantic retrieval. No account, API key, subscription, or cloud inference service is required.
- The application, chat model weights, and embedding model are stored separately.
- Conversation history and semantic indexes are stored locally in SQLite.
- Streaming, cancellation, and context budgeting are core functionality.
- Optional capabilities are added only after the core chat experience is reliable.

## Current scope

The application includes a desktop chat window, llama.cpp inference, local conversation storage, streaming generation, stop generation, model management, hybrid episodic memory, and the persistent Oblivion Core. Chat uses one continuous conversation history rather than separate conversation tabs. The core stores model-independent identity, a factual self-model, persistent goals, recorded experiences, and source-aware long-term memories in the existing local SQLite database. Its identity survives model changes.

Oblivion's output pipeline replaces the em dash character (Unicode U+2014) in prose before display and storage. Historical assistant messages are sanitized when displayed, without rewriting the conversation database. Literal code blocks and inline code are exempt.

The automatic updater protects locally modified source files. It compares installed files with the previously installed GitHub version, saves local modifications under `.oblivion-local-overrides/`, updates unmodified files, and reapplies the protected local copies. Local overrides remain in place until their contents match the upstream version. If the previous-version baseline cannot be retrieved, the updater aborts before changing source files.

Conversation messages support Markdown formatting, including `**bold**`, `*italic*`, and `***bold italic***`. Escaped asterisks remain literal. Formatting is applied when the streamed response is rendered into conversation history.\n\nAssistant output is written to the conversation database as each streamed fragment arrives. Stopping generation or closing the application therefore preserves the unfinished response instead of discarding it. Memory reflection and extraction run separately from the response lifecycle, so they do not keep the Send control disabled.\n\nThe Settings dialog includes **Correct memories**, where the user can inspect active memories, edit an incorrect entry, or mark it incorrect so it is excluded from future retrieval. Manual corrections are recorded as explicit user-confirmed memories, while the original conversation and message provenance remain attached. Marking a memory incorrect retains its record for audit history but removes it from active retrieval.\n\nAfter a completed response, the currently loaded local model extracts durable information from the user's latest message. Each accepted memory must include a verbatim source quote and records its category, confidence, evidence type, conversation, message ID, and timestamp. Explicit corrections can supersede earlier memories while preserving the original record. Inferred memories are labelled and have their confidence capped. Memory extraction is best-effort and cannot block chat. Relevant memories are retrieved into later prompts with their provenance. The extractor excludes credentials, account identifiers, financial account details, and highly sensitive personal information.

When a new user message follows an assistant response, a separate local reflection pass checks whether it contains explicit feedback about that preceding response. Clear corrections and independently stated confirmations are stored with the exact feedback quote and links to both message IDs. Ambiguous reactions such as "thanks", greetings, topic changes, and silence are not treated as approval. Reflections become recorded lessons in the persistent core and are added to the context for the response that follows the feedback; they do not automatically rewrite memories or modify model weights. Reflection is best-effort and cannot block chat.

Conversation retrieval combines SQLite FTS5/BM25 lexical search with semantic embeddings from the local FastEmbed model `BAAI/bge-small-en-v1.5`. Embeddings are generated locally, persisted per message, and reused. The embedding model is downloaded to `%LOCALAPPDATA%\\Oblivion\\embedding-models` on first semantic retrieval; if it is unavailable, memory falls back to lexical search and chat continues. Existing history is indexed incrementally in batches. Retrieved excerpts are supplied as historical context with their conversation title and timestamp.

Explicit source-cited web research is implemented using public retrieval and local-model synthesis. Voice interaction and autonomous external task execution are not implemented yet. Autonomous failure recovery is also active for failed code-change requests: Oblivion records a persistent incident, inspects local runtime details, recent logs and mod-health reports, then makes one bounded repair attempt through the reversible code editor. Syntax and isolated project tests run before a repair is staged. The incident history records the original failure, diagnostic evidence, attempted repair and outcome so repeated failures can be recognised. Recovery never loops indefinitely and reports when it cannot make a safe repair. Autonomous software self-improvement is active: whenever the application becomes idle after a new user message, Oblivion can review her architecture, project inventory, explicit feedback, recorded outcomes, failed mods, and recent code changes. A candidate needs at least 0.70 confidence, traceable evidence, and a concrete verification strategy. Self-improvement runs in a background worker and does not disable Send or Stop; chat requests can be submitted while a review is running. Foreground chat now pre-empts active background inference at the next generated token. Interrupted memory and self-improvement operations yield the model, then retry when chat becomes idle. The GGUF chat model is not used concurrently with its own memory and self-improvement workers. Screen vision runs through a separate local Ollama process; chat requests wait for an in-flight vision request to finish, and observation does not start during foreground chat or learning. There are no time-based review or change cooldowns; the evidence threshold and serial validation are the safeguards. Changes are implemented through the reversible project-wide code editor, with regression tests and validation. Weak candidates are rejected, and no-change is a valid result. The process uses the local model and does not run while a response or memory-learning task is active.

## Requirements

- Windows 10/11, 64-bit
- Python 3.11
- A GGUF chat/instruct model compatible with llama.cpp
- Enough RAM/VRAM for the selected model and context size
- Optional for screen observation: local Ollama with a vision-capable model (default: `qwen2.5vl:7b`)

## Setup

On Windows, run `launch.ps1` in PowerShell. It is also the bootstrap installer: a new user can download just this one file into an otherwise empty folder and run it. The script downloads the latest application source from GitHub, creates the required folders, installs Python 3.11 when needed, creates the virtual environment, installs application dependencies and the prebuilt CUDA inference engine, then starts Oblivion. No repository checkout, Git, GitHub Copilot, or pre-created project folders are required. If Windows blocks the script, use the included `Launch Oblivion.bat` when available; it starts PowerShell with a process-scoped execution-policy bypass. On later launches, the updater checks the GitHub `main` branch and preserves the local virtual environment, model weights, and user data. Local modifications belong in the root-level `mods/` folder, which mirrors the project directory structure. For example, put a replacement module at `mods/src/oblivion/app.py`. The launcher applies these files over the downloaded application source at every startup, so upstream updates cannot overwrite the mod copies. Before opening the chat window, Oblivion checks enabled mods for Python syntax errors, application startup failures, and project regression-test failures. When a failure can be traced to one mod, that mod is automatically disabled and the clean upstream file is restored. The failed mod remains in `mods/` with a failure report in local data, so Oblivion can inspect and repair it. The **Manage mods** dialog displays outstanding fallback diagnostics. Files in `mods/` are excluded from automatic downloads and remain under local control. **Settings → Manage mods** lists every file in that folder and lets you enable or disable each override individually. Disabled mods are not applied, and the launcher restores the corresponding clean upstream file before updating or starting the application. Changes take effect on the next launch. The clean source snapshots are kept in `.oblivion-mod-bases/` so disabling a previously active mod does not leave its code behind. Files created by mods are tracked separately and removed from the installed project when disabled, unless a later upstream update introduces the same file. If GitHub is unavailable, the launcher continues with the installed version. It then installs Python 3.11 if needed, creates the virtual environment, installs the application and CUDA inference engine, and starts Oblivion.

At startup, Oblivion detects the CPU, physical RAM, total GPU memory and currently free NVIDIA VRAM, then ranks current GGUF models by what the machine can actually run with runtime headroom. The current hardware tiers include Qwen3.8-27B Q4 for GPUs with at least 20 GB free, gpt-oss-20B MXFP4 for GPUs with at least 14 GB free and 24 GB system RAM, and Qwen3.5-9B Q4 for more modest machines, with Qwen3-4B as a compatibility fallback. She checks the matching public Hugging Face repository, downloads the selected model if it is not already installed, and configures its context and CPU threads. The download runs in the background, can be cancelled, and resumes from its partial file on the next launch. The primary model loads before screen observation, semantic warm-up or autonomous maintenance starts, so startup tasks cannot block one another. Model weights remain outside Git in `models/`. No cloud inference, API keys or provider accounts are used.

## Data

Application settings, conversation history, and the embedding-model cache live under `%LOCALAPPDATA%\\Oblivion`. Removing or updating the application must not delete conversations or model files.

## Development

```powershell
pip install -e ".[dev]"
pytest
```

The project is being rebuilt in verified stages. The acceptance criterion for the first stage is a repeatable local chat session: load a selected model, send a message, receive streamed text, stop generation, close and reopen the app, and retain the conversation.


## Self-knowledge and code mods

At startup, Oblivion builds a source-grounded architecture inventory from the installed Python package. It records modules, top-level classes and functions, docstring summaries, internal imports, and reverse dependencies. A capability register distinguishes implemented, partial, and not-yet-implemented features. This inventory is injected into the model's system context so Oblivion has concrete information about how its current installation is structured and what it can actually do.

The dependency map supports transitive impact analysis: if a module changes, Oblivion can identify which modules depend on it and which critical subsystems are affected. Criticality is impact information, not a prohibition on editing. The intended development workflow is to inspect source and tests, trace dependencies and data contracts, plan a reversible change under `mods/`, run relevant checks, and report verified results and remaining uncertainty.

The conversational code editor recognises explicit requests to change Oblivion and can create, update, or remove project files across application modules, tests, configuration, documentation, and launcher code. The autonomous self-improvement worker also invokes this same editor during idle periods when its evidence gate is satisfied. A failed mod is not discarded: its original source is available to the editor, and a successful repair clears its failure status and re-enables it. It first asks the local model to plan the complete set of affected files, then generates each file using the architecture inventory, dependency impact, existing source, and the rest of the change plan. There is no UI-only or core-module allowlist. Changes are written as mirrored overrides under `mods/`, leaving upstream files untouched. The editor validates Python syntax and stages the proposed project in a temporary workspace. When pytest is installed, it runs the project test suite there before applying the mods. A failing test suite prevents the changes from being written. The result and checks are recorded in the local code-mod history. Settings → Manage mods can disable each resulting file override, and changes take effect on the next launch.

Conversational reasoning and autonomous self-improvement now share a structured project execution environment. When a request calls for current project inspection, Oblivion can select tools to refresh her architecture map, inspect runtime health and recent code changes, list files, read bounded source files, search source text, run full-project compilation and pytest in the temporary validation workspace, and inspect Git status or whitespace errors. She receives each actual result before choosing her next action. When she judges a change worthwhile, she can invoke the same reversible CodeModEngine used by autonomous self-improvement. Tool calls are structured and bounded; arbitrary shell commands and access to unrelated user files are not exposed. Foreground cancellation is honoured between tool actions.

The test workspace is temporary, but it is not an operating-system security sandbox. A test timeout is reported as inconclusive, and syntax or test success cannot guarantee that every runtime interaction is correct. File deletion uses reversible tombstone mods under `mods/.delete/`; the launcher applies them after normal file mods, and disabling a tombstone restores the upstream file on the next launch.


### Continuous learning and knowledge consolidation

Oblivion extracts source-grounded memories from user messages and records
explicit feedback about the immediately preceding assistant response. Repeated
observations reinforce existing memories while preserving their message-level
evidence trail. The local model periodically reconciles active memories,
response reflections, accepted screen observations, and prior insights.

Accepted screen observations participate in consolidation as time-bound
experiences. They can support insights when independent evidence exists, but
they are never converted directly into durable user memories. Rejected
interpretations remain negative feedback, with the reason explicitly unknown,
and cannot support positive insights. Every insight retains references to the
memory, reflection, and/or accepted experience records that support it.
Insights enter the persistent model context as hypotheses, not facts.
Memory revisions retain an audit trail and require evidence and at least 0.70
confidence. The normal conversation prompt retrieves relevant memories and
relevant accepted screen evidence instead of dumping the entire experience log.

The learning worker records failures instead of silently swallowing them.
Failures are retained in the core experience history and surfaced in the
application status. Learning jobs are persisted against their source messages. If foreground
chat interrupts background learning, the same message remains pending and is
retried after chat yields; unfinished jobs are restored after an application
restart, and completed jobs are not duplicated. Completed steps are idempotent. Malformed model output is reported as a learning failure; it does
not block chat. Semantic retrieval can fall back to lexical retrieval, and
failures during semantic warm-up or indexing are recorded.

### Autonomous self-evaluation

After the source-study pass is current, Oblivion evaluates whether her cognitive
loop is actually connected: observation, experience capture, evidence
validation, extraction, reconciliation, retrieval, application, outcome
reflection, and feedback. She compares the architecture map and source-hash-bound
code study with runtime counts and failure records. Each accepted finding must
cite a real project path, a symbol in that file, and an exact source excerpt.
The report distinguishes connected, partially connected, missing, failing,
and unverified capabilities. The first evaluation runs during the first complete idle review after
the source-study pass is current; subsequent evaluations are batched after six
additional learning evidence records. Findings are saved as experiences,
included in live reasoning context, and supplied to the autonomous code-review
process. The **Self-evaluation** button opens the latest report. An evaluation
is not proof that runtime behaviour or tests passed.

## Live observation and confidence-gated learning

When the desktop app is open, screen observation runs automatically when system headroom allows. It checks foreground-app metadata and CPU, RAM, GPU utilisation, and VRAM pressure. Screens are captured transiently, resized, and sent only to the local Ollama vision endpoint at `127.0.0.1:11434`; raw screenshots are never saved. The default vision model is `qwen2.5vl:7b`, overridable with `OBLIVION_OLLAMA_MODEL`.

Observation slows down during games or heavy workloads and pauses under critical resource pressure. Chat and memory-learning work take priority. If a vision request is already running when a chat message is sent, the message is queued until that request finishes or times out. The **Learning** button opens a review queue. Observations at or above the configurable confidence threshold (default 0.70) are accepted automatically; lower-confidence observations remain pending for explicit agreement or disagreement. The **Agree All** and **Disagree All** actions apply to the current pending queue. Acceptance provenance is retained, and acceptance never increases the model's original confidence. Accepted evidence can be retrieved into relevant future prompts and considered during knowledge consolidation. Disagreement is retained as feedback, but Oblivion does not infer why the interpretation was rejected. Observation can be paused or resumed from the review window. Screen observation requires Ollama to be running locally with a vision model installed; if it is unavailable, the chat application remains usable and observation retries with backoff.

## Local vision-model benchmark

Oblivion can run the vision benchmark directly from chat. Ask her to run the vision benchmark; she uses the configured dataset or opens a file picker for a labelled JSONL dataset, then benchmarks the installed vision-capable Ollama models in a background worker. The standalone command remains available. Images are sent only to the loopback Ollama API. Results include exact-label accuracy, per-image latency, CPU/RAM snapshots, and NVIDIA GPU/VRAM snapshots when NVML is available. The runner does not download models, send images to a cloud service, change the active screen-observation model, or select a winner automatically.

Create a JSONL dataset with one object per line. Each image path is relative to the JSONL file:

```json
{"id":"desktop-settings","image":"images/settings.png","prompt":"Describe the visible settings page.","expected_contains":["Settings","Appearance"]}
{"id":"desktop-toolbar","image":"images/toolbar.png","prompt":"Which controls are visible?","expected_contains":["Search","Save"]}
```

Run from the project environment:

```powershell
python -m oblivion.benchmark --dataset path\\to\\benchmark.jsonl
```

By default, the runner discovers installed vision-capable models by their Ollama tags. To benchmark a chosen set, pass exact installed model tags:

```powershell
python -m oblivion.benchmark --dataset path\\to\\benchmark.jsonl --models qwen2.5vl:7b qwen3-vl:4b
```

Oblivion first checks `OBLIVION_BENCHMARK_DATASET`, `benchmark-data/vision-benchmark.jsonl`, and `data/vision_benchmark/benchmark.jsonl`; if none exists, she asks you to select the JSONL file. The report is written to `benchmark-results/vision-benchmark.json` unless `--output` specifies another path. A model must already be installed; the runner never pulls one automatically. The dataset needs labelled screenshots to calculate accuracy. Matching is case-insensitive exact substring matching, so labels should be chosen to reflect objectively checkable content. This score is not a human quality rating. GPU metrics require the NVIDIA management library and a supported NVIDIA driver; otherwise those fields are reported as unavailable. This first version measures inference latency and system resource snapshots, but does not yet isolate chat-interference or measure task-level OCR quality beyond the supplied labels.
