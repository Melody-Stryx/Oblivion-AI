# Implementation reference

This document explains the technical direction and verification expectations for the capabilities listed in [ROADMAP.md](ROADMAP.md).

**Source of truth:** ROADMAP.md is the single, ordered feature checklist and the source of development priorities. This document is supporting engineering reference. It must not introduce a competing roadmap, stages, deadlines, or a second priority list.

## Working principles

- Build and verify the next unchecked item in ROADMAP.md before moving on, unless a confirmed defect in an existing capability blocks it.
- Preserve working behaviour. Do not remove or replace an existing capability merely to simplify the architecture.
- Prefer small, reversible changes with focused regression tests.
- A module, setting, mock, or passing isolated unit test does not prove that a user-facing capability works.
- Record the difference between implemented, tested in automation, and accepted on Melody's Windows machine.
- Keep the normal chat path responsive. Background work must yield to foreground conversation and respect CPU, RAM, GPU and VRAM limits.
- Oblivion may inspect and improve her own project, but changes must be recoverable, validated, and reported honestly.
- Do not represent computational state or human-like language as proof of subjective experience.

## Technical direction by capability

### Reliable conversation

Keep the desktop chat as a thin interface to a dependable local inference and conversation layer. Preserve streaming, cancellation, message persistence, context management, model configuration, and recoverable errors. The configured model must not be silently replaced by a recommendation.

Verification must include a real model load and sustained conversation on Windows, streaming output, cancellation, restart with conversation history intact, and context-overflow handling. Automated tests are necessary but not sufficient.

### Memory and continuity

Use the local persistent store for conversation history, source-linked memories, identity, experiences, goals and self-model data. Keep provenance and distinguish direct observations, user-provided information, research, inference and plans. Corrections must supersede or deactivate inaccurate retrieval without erasing the audit trail.

Verify retrieval across sessions and restarts, correction behaviour, source attribution, and that memory work cannot block chat.

### Real-time screen observation

Keep perception independent from the foreground chat inference path where practical. Observation should be controllable, resource-aware and event-oriented: identify relevant changes, interpret them in context, and surface useful information rather than repeatedly narrating the screen.

Verify actual capture, recognition quality, latency, pause/resume controls, privacy boundaries, resource use and coexistence with chat. A working vision service alone does not establish useful real-time assistance.

### Voice interaction

Treat speech input and output as another interaction interface to the same persistent Oblivion identity and conversation state. Avoid creating a separate assistant persona or disconnected memory.

Verify recognition, interruption, speech output, turn-taking and continuity with typed conversation.

### Practical assistance and tool use

Expose capabilities through structured, scoped tools rather than giving model text unrestricted execution. Tool results must be returned to the model as evidence. Keep permissions and effects explicit, and verify file changes, commands and external actions before reporting success.

Verify both successful and failed tool paths, malformed requests, permission boundaries, cancellation and recovery.

### Independent development and autonomy

Use a persistent runtime to coordinate events, attention, working context, goals, task state, background investigation and execution. The runtime should remain lightweight while idle; model inference should be invoked when it adds value. Foreground chat takes priority.

For self-modification, use a reversible change path: inspect relevant source, explain the intended change internally, apply the change, run syntax and focused regression checks, then verify the application-level result. Persist the attempt and outcome so interrupted work can be resumed or diagnosed. Do not retry failures indefinitely.

### Resource management and recovery

Monitor CPU, RAM, swap, GPU and VRAM where available, along with active processes and task state. Schedule background inference conservatively and adapt to foreground load. Preserve user data and provide clear logs and diagnostics.

Verify behaviour under resource pressure, model-load failures, interrupted tasks, application restarts and supervisor restarts on the target Windows machine.

## Current implementation notes

These are observations from the repository documentation, not a claim that every feature has passed end-to-end acceptance:

- The application has a Windows desktop chat shell, llama.cpp adapter, local SQLite persistence, streaming generation and cancellation paths.
- The persistent core includes identity, factual self-model, goals, experiences and source-aware memories.
- Conversation retrieval uses lexical and local semantic search; memory extraction and reflection are background operations.
- Project-scoped structured tool execution, source inspection and reversible code modification are documented as implemented.
- Explicit source-cited web research is documented as implemented.
- A separate local vision service is documented; real-time screen assistance still requires practical acceptance testing.
- A separate runtime supervisor and lightweight system telemetry are documented. The supervisor does not yet own the full task scheduler, perception, memory or self-improvement lifecycle.
- Voice interaction and cross-platform continuity are not yet implemented according to the README.

Treat these notes as a starting inventory. Re-inspect source and run the relevant tests before relying on any status statement. Update this section when implementation facts change.
