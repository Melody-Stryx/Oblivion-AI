# Development roadmap

## Foundational workstream: autonomous runtime

This is a cross-cutting architectural foundation, not a change to Oblivion's intended identity or final capabilities. It should be developed alongside the existing stages and expanded as perception, reasoning, memory, tools, and self-improvement mature. The desktop chat application is one interface to Oblivion, not the process that defines or contains her.

- [ ] Establish a persistent runtime supervisor that can operate independently of the desktop chat interface (initial process-lifecycle foundation implemented; target-Windows acceptance pending).
- [ ] Implement continuous, lightweight monitoring of relevant system and application events, resource availability, active workloads, errors, and runtime health (initial CPU, RAM, swap, process, desktop-process, NVIDIA utilisation and VRAM telemetry implemented; event-stream and target-Windows validation pending).
- [ ] Maintain a live operational self-model covering available capabilities, loaded models, connected services, current tasks, resource state, and known limitations.
- [ ] Build an event-driven autonomous loop: observe, update context, identify worthwhile goals or tasks, prioritise, plan, act, verify outcomes, and retain relevant experience.
- [ ] Persist goals, plans, task state, decisions, and execution results so work can resume safely after interruption or restart.
- [ ] Coordinate foreground conversation, perception, research, memory, learning, and self-improvement through a shared resource-aware scheduler.
- [ ] Support autonomous initiation of useful research, investigation, maintenance, and development without requiring a user prompt for each activity.
- [ ] Let the runtime adapt its reasoning depth and workload to task importance, uncertainty, deadlines, and available resources. Continuous operation must not require continuous large-model inference.
- [ ] Provide observable status, diagnostics, and an auditable history of autonomous decisions and actions.
- [ ] Validate actions and their outcomes; distinguish completed work from attempted, failed, interrupted, or merely planned work.
- [ ] Preserve recovery paths for self-modification and persistent-state changes, with appropriate permission boundaries for consequential external actions.
- [ ] Verify that the supervisor starts, remains operational, handles failures, and resumes persisted work on the target Windows machine.

Acceptance criteria: Oblivion can remain operational without the chat window being active; react to relevant events; maintain an accurate view of her runtime state; independently select and execute appropriate tasks; coordinate work without starving foreground interaction; recover from interruption; and report verifiable outcomes. The supervisor should remain lightweight while idle and invoke deeper model reasoning when useful.

## Stage 1: dependable local chat

- [x] Clean application foundation
- [x] Desktop chat shell
- [x] Local SQLite conversation persistence
- [x] Replaceable llama.cpp adapter
- [x] Basic unit tests
- [ ] Validate model loading on the target Windows machine
- [ ] Validate real streamed generation and cancellation
- [ ] Add robust context budgeting and recoverable context overflow
- [ ] Add model download and hardware-aware configuration
- [ ] Package a stable Windows application

## Stage 2: ChatGPT-quality interaction

- [ ] Message editing and regeneration
- [ ] Conversation search and management
- [ ] Markdown/code rendering and copy actions
- [ ] Attachments and image understanding
- [ ] Reliable token counting and context summarisation

## Stage 3: intelligence and knowledge

- [ ] Pluggable model routing
- [ ] Optional local research and source verification
- [x] Project-scoped structured tool calling with enforced capability boundaries (shared by conversation and autonomous self-improvement)
- [ ] Broader external integrations with separately scoped permissions
- [ ] Structured reasoning and calculation tools

## Stage 4: personal companion capabilities

- [ ] Persistent identity and long-term memory
- [ ] Voice input and output
- [ ] Screen observation
- [ ] Resource-aware scheduling and controlled autonomy

A stage is not considered complete until its acceptance tests pass on the target machine. A feature is not considered implemented merely because its module exists.
