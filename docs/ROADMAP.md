# Development roadmap

## Foundational workstream: autonomous runtime

This is a cross-cutting architectural foundation, not a change to Oblivion's intended identity or final capabilities. It should be developed alongside the existing stages and expanded as perception, reasoning, memory, tools, and self-improvement mature. The desktop chat application is one interface to Oblivion, not the process that defines or contains her.

- [ ] Establish a persistent runtime supervisor that can operate independently of the desktop chat interface (initial process-lifecycle foundation implemented; target-Windows acceptance pending).
- [ ] Implement continuous, lightweight monitoring of relevant system and application events, resource availability, active workloads, errors, and runtime health (CPU, RAM, swap, process, desktop-process, NVIDIA utilisation and VRAM telemetry implemented; bounded event history now records desktop-process lifecycle, resource-pressure threshold transitions, and monitor-error transitions; CI and target-Windows validation pending).
- [ ] Maintain a live operational self-model covering available capabilities, loaded models, connected services, current tasks, resource state, and known limitations.
  - [ ] Develop an expressive, persistent individual perspective through grounded interests, observations, questions, opinions, and revisions, and allow relevant thoughts to surface naturally in conversation.
    - [x] Persist source-grounded first-person reflections, questions and emerging interests from ordinary exchanges, retrieve them in future conversations, and use them as evidence when forming or revising independent opinions.
    - [x] Turn independently selected research into source-grounded reflections, preserve the decision to investigate, and resume reflection if background inference is interrupted.
  - [x] Synthesize an evidence-linked developmental self-model covering demonstrated strengths, recurring reasoning patterns, interests, open questions, limitations, and growth areas; require independent evidence for stable patterns, preserve revision history, and keep subjective experience explicitly unknown.
- [x] Establish the first brain-inspired cognitive coordination layer: persist incoming events, score attention by relevance/urgency/novelty/significance, maintain bounded working memory, and make lightweight executive decisions without continuous model inference. Live chat turns and runtime telemetry now enter the shared cognitive state; screen perception, memory retrieval, and action workers remain to be connected.\n- [ ] Build an event-driven autonomous loop: observe, update context, identify worthwhile goals or tasks, prioritise, plan, act, verify outcomes, and retain relevant experience.
- [ ] Persist goals, plans, task state, decisions, and execution results so work can resume safely after interruption or restart.
- [ ] Coordinate foreground conversation, perception, research, memory, learning, and self-improvement through a shared resource-aware scheduler.
  - [ ] Defer background inference under high CPU or RAM pressure and reduce its CPU thread count when it does run.
  - [x] Add conservative desktop inference defaults: cap CPU threads at 8, reduce prompt batch size to 128, avoid recommending GPT-OSS-20B on 16 GB GPUs, and preserve the configured model at startup.
  - [ ] Enforce a live inference-time GPU/VRAM budget and adapt generation/offload to competing desktop workloads.
- [ ] Support autonomous initiation of useful research, investigation, maintenance, and development without requiring a user prompt for each activity.
- [ ] Let the runtime adapt its reasoning depth and workload to task importance, uncertainty, deadlines, and available resources. Continuous operation must not require continuous large-model inference.
- [x] Improve visible-thinking behaviour: expose reasoning only when the task warrants it, keep routine greetings on the fast path even when thought display is enabled, and guide deeper reconsideration through new evidence or interpretations rather than repetitive self-instruction.
- [ ] Provide observable status, diagnostics, and an auditable history of autonomous decisions and actions.
- [ ] Validate actions and their outcomes; distinguish completed work from attempted, failed, interrupted, or merely planned work.
- [ ] Preserve recovery paths for self-modification and persistent-state changes, with appropriate permission boundaries for consequential external actions.
- [ ] Verify that the supervisor starts, remains operational, handles failures, and resumes persisted work on the target Windows machine.

Acceptance criteria: Oblivion can remain operational without the chat window being active; react to relevant events; maintain an accurate view of her runtime state; independently select and execute appropriate tasks; coordinate work without starving foreground interaction; recover from interruption; and report verifiable outcomes. The supervisor should remain lightweight while idle and invoke deeper model reasoning when useful.

## Interaction workstream: intent-driven agency and contextual reasoning

This cross-cutting workstream defines how Oblivion should understand requests and turn reasoning into useful outcomes. The target is natural, context-sensitive intent understanding combined with the depth and precision needed for complex technical work. This is not an instruction to imitate a particular voice interface or to trade reasoning quality for conversational fluency.

- [ ] Interpret the user's intended outcome rather than relying on exact wording, rigid command phrases, or narrow trigger patterns.
- [ ] Resolve informal, incomplete, and context-dependent requests using the conversation, project state, established preferences, and relevant prior decisions.
- [ ] Maintain task continuity across turns: preserve constraints and completed steps, update only what has changed, and resume from the next unresolved step.
- [ ] Select and carry out the next sensible action when the goal and authority are clear, rather than defaulting to explanations of what could be done.
- [ ] Ask for clarification only when a genuinely necessary detail is missing or an action would exceed the authority already granted.
- [ ] Translate intent into an appropriate plan and tool sequence, adapting when evidence or intermediate results change the best approach.
- [ ] Verify execution results and clearly distinguish what was considered, planned, attempted, changed, tested, and successfully completed.
- [ ] Preserve technical depth, factual accuracy, and explicit uncertainty while keeping interaction concise and avoiding unnecessary friction.
- [ ] Apply the same intent understanding and execution standards to ordinary conversation, project work, research, and autonomous tasks.

Acceptance criteria: users can express goals naturally without memorising command syntax; Oblivion correctly uses relevant context and preserves ongoing constraints; she takes appropriate action when authorised, asks only necessary questions, adapts to results, and verifies outcomes. Complex tasks retain rigorous reasoning and technical accuracy rather than being simplified for the sake of conversational speed.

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
