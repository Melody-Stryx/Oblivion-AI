# Development roadmap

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
- [ ] Tool calling with explicit permissions
- [ ] Structured reasoning and calculation tools

## Stage 4: personal companion capabilities

- [ ] Persistent identity and long-term memory
- [ ] Voice input and output
- [ ] Screen observation
- [ ] Resource-aware scheduling and controlled autonomy

A stage is not considered complete until its acceptance tests pass on the target machine. A feature is not considered implemented merely because its module exists.
