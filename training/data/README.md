# Oblivion model-training data

Keep private training data on the local machine. Do not commit conversation exports,
personal transcripts, credentials, or other private material to this repository.

Each JSONL line is one complete conversational training example:

```json
{"messages":[{"role":"user","content":"A user message."},{"role":"assistant","content":"The target Oblivion response."}]}
```

A record may contain multiple alternating user/assistant messages and an optional
system message. It must contain at least one user message, at least one assistant
message, and end with an assistant response.

Maintain two files locally:

- `train.jsonl`: examples used to update the adapter.
- `eval.jsonl`: separate examples never used for gradient updates.

Dataset curation rules:

- Include examples that demonstrate a real conversational skill, not merely a
  preferred phrase or a stock response.
- Prefer complete exchanges with enough context to make the assistant's response
  intelligible.
- Include disagreement, correction, uncertainty, humour, topic changes, quiet
  conversational moments, and assistant-initiated observations where authentic.
- Preserve the distinction between a supported conclusion and an invented claim
  about inner experience. Do not train Oblivion to claim consciousness as fact.
- Remove sensitive personal details unless they are essential and explicitly
  approved for this training purpose.
- Do not use the same conversation or near-duplicate exchange in both splits.
- Exclude assistant responses that were corrected, rejected, or identified as
  generic or inaccurate. Keep the corrected response where it is demonstrably better.
- Quality and behavioural diversity matter more than raw example count.

The trainer validates the JSONL structure and requires a separate held-out set.
It does not automatically ingest the SQLite conversation database.
