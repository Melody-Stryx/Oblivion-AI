# Oblivion development roadmap

## Current build: fast local conversation

- [x] Local GGUF inference with startup preload and GPU offload
- [x] Prompt/KV cache for repeated conversation prefixes
- [x] Keep hidden reasoning out of user-visible replies
- [x] Persistent SQLite conversations
- [x] Restore the active conversation when the app restarts
- [x] Persistent identity and structured experience records
- [x] Optional local Qwen3 VoiceDesign speech output
- [x] Decouple text-response completion from speech playback; keep voice synthesis in its own worker
- [ ] Verify independent text completion and uninterrupted voice playback in the running application
- [ ] Native Qwen3 frame-streaming audio aligned with streamed chat generation

## Interaction learning

- [x] Extract durable knowledge from user messages using the local model
- [x] Require exact source-message evidence for every extracted memory
- [x] Exclude credentials, sensitive identifiers, transient questions, hypotheticals, and quoted third-party text
- [x] Track evidence, confidence, occurrences, and independent conversations
- [x] Reinforce repeated observations instead of creating duplicates
- [x] Reflect on explicit corrections and clear confirmations of prior responses
- [x] Automatically activate explicit memories at confidence >= 0.70
- [x] Keep uncertain or inferred memories in a review queue
- [x] Let the user approve, dismiss, or forget learned memories
- [x] Run learning after an idle period so it does not delay foreground replies
- [x] Retrieve relevant learned memories in future conversations
- [ ] Verify incremental learning across complete conversations, including historical backfill
- [ ] Build and maintain a coherent user profile from personal details and recurring conversational context
- [ ] Verify reliable profile recall independently of the wording of the current question
- [ ] Verify that Oblivion asks naturally when relevant user information is unknown, and does not repeat questions once learned
- [x] Add turn-level social-intent guidance: recognise invitations, reciprocal questions, humour, disclosure, corrections, emotional cues, continuations, and topic changes
- [ ] Verify natural conversational flow against real conversations: context-sensitive responses, varied cadence, appropriate initiative, and no habitual filler questions or scripted openers
- [ ] Build a repeatable social-intelligence evaluation set covering indirect meaning, reciprocal questions, humour, emotional nuance, disagreement, and conversational initiative
- [ ] Consolidate related memories: merge duplicates, refine wording, and connect concepts
- [ ] Detect contradictions across observations and preserve competing evidence until resolved
- [ ] Re-evaluate confidence using recency, recurrence, source quality, and correction history
- [ ] Distinguish user knowledge, shared experience, and Oblivion's own evidence-based conclusions
- [ ] Develop durable, revisable opinions from accumulated evidence rather than merely copying user preferences
- [ ] Add periodic learning summaries and visible change history

## Active learning and initiative

- [ ] Resume independent curiosity and investigation scheduling
- [ ] Research questions that arise from conversations, with source provenance
- [ ] Track open questions and revisit them when new evidence appears
- [ ] Verify outcomes of advice and actions, not just user-stated facts

## Autonomy

- [ ] Restore source-code study and architecture understanding
- [ ] Restore evidence-gated self-review and reversible self-improvement
- [ ] Restore resource-aware background scheduling
- [ ] Add screen and application awareness with explicit privacy controls

A capability is not complete because a module exists. It must be integrated, exercised, and verified in the running application.
