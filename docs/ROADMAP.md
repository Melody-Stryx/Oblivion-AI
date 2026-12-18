# Oblivion development roadmap

## Current build: fast local conversation

- [x] Local GGUF inference with startup preload and GPU offload
- [x] Prompt/KV cache for repeated conversation prefixes
- [x] Keep hidden reasoning out of user-visible replies
- [x] Automated unit tests for storage, memory learning, sensitive-data rejection, stream filtering, and the training dataset validator
- [ ] Run the unit tests in CI (workflow prepared; needs repository workflow permission to land)
- [x] Persistent SQLite conversations
- [x] Restore the active conversation when the app restarts, with latest-conversation recovery if browser storage is lost
- [x] Persistent identity and structured experience/reflection records, visible in the learning panel
- [ ] Verify optional local Qwen3 VoiceDesign reference generation and native Qwen3 Base speech output on a fresh Windows/RTX install
- [ ] Native Qwen3 frame-streaming audio aligned with streamed chat generation (sentence-segment PCM streaming is implemented; frame alignment is not yet verified)

## Model adaptation (QLoRA)

**Core principle:** Behavioural prompts guide how Oblivion thinks and behaves, never
what she must think. Her learned beliefs and opinions must not be overwritten merely
because a behavioural prompt suggests a different conclusion. Training must reward
evidence-based reasoning, intellectual honesty, and justified revision, not conformity
to a predetermined viewpoint.

- [x] Select QLoRA as the initial parameter-efficient training method
- [x] Add an isolated Qwen3-14B QLoRA training scaffold using Unsloth
- [x] Define a local-only conversational dataset format and curation rules
- [x] Define a fixed belief-integrity evaluation suite before curating training examples ([evaluation spec](../training/evaluation/belief-integrity.md))
- [ ] Prepare and review a diverse, high-quality training dataset
- [ ] Verify the isolated training environment on the RTX 4090 Laptop GPU
- [ ] Train the first adapter and record baseline/evaluation metrics
- [ ] Compare base and adapted models on a fixed behavioural evaluation set
- [ ] Export the accepted adapter for llama.cpp inference
- [ ] Integrate adapter activation with a reversible off switch
- [ ] Verify response quality, latency, memory use, and reasoning regressions

## Interaction learning

- [x] Extract durable knowledge from user messages using the local model
- [x] Require exact source-message evidence for every extracted memory
- [x] Deterministically exclude credentials, sensitive identifiers, transient questions, hypotheticals, and quoted third-party text from learned memories
- [x] Track evidence, confidence, occurrences, and independent conversations
- [x] Reinforce repeated and paraphrased observations instead of creating duplicates, with negation/number guards
- [x] Reflect on explicit corrections and clear confirmations of prior responses
- [x] Automatically activate explicit memories at confidence >= 0.70
- [x] Keep uncertain or inferred memories in a review queue
- [x] Let the user approve, dismiss, correct, or forget learned memories
- [x] Run learning after an idle period so it does not delay foreground replies
- [x] Retrieve relevant learned memories in future conversations
- [ ] Verify incremental learning across complete conversations, including historical backfill
- [ ] Build and maintain a coherent user profile from personal details and recurring conversational context
- [x] Provide an explicit `/name {name}` command that persists the user's name in the profile
- [x] Use the persistent profile name in model-visible timestamps and chat labels
- [ ] Verify reliable profile recall independently of the wording of the current question
- [ ] Verify that Oblivion asks naturally when relevant user information is unknown, and does not repeat questions once learned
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
