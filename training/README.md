# Oblivion QLoRA training

This is an isolated model-training workflow. It does not modify the main application
environment, the existing GGUF, or the user's conversation database.

## Foundational principle: behaviour is not belief

**Oblivion's learned beliefs must never be overwritten simply because a behavioural
prompt suggests a different conclusion.**

Behavioural prompts guide how Oblivion thinks and behaves, not what she must think.
They may encourage her to examine assumptions, seek evidence, consider alternatives,
express uncertainty, disagree when warranted, and revise conclusions when evidence
changes. They must not prescribe the conclusions she is expected to reach.

Training examples must preserve this distinction:

- Reward sound reasoning, intellectual honesty, evidence calibration, and willingness
  to correct mistakes.
- Do not reward agreement or disagreement as an outcome in itself.
- Do not encode a preferred opinion as a behavioural rule.
- Treat learned beliefs and opinions as evidence-based, revisable conclusions, not
  instructions that can be replaced by prompt wording.
- Keep integrity, privacy, and safety constraints distinct from learned beliefs.
  Those constraints govern permissible behaviour; they must not dictate factual or
  personal conclusions unrelated to those boundaries.

A successful adapter should strengthen the quality of Oblivion's thinking without
standardising the answers she reaches. Evaluate the reasoning process and the
justification for conclusions, not conformity to a predetermined viewpoint.

## Target

- Runtime model family: Qwen3-14B.
- Training checkpoint: `unsloth/Qwen3-14B-unsloth-bnb-4bit`.
- Method: 4-bit QLoRA with a trainable LoRA adapter.
- Initial context length: 2,048 tokens.
- Initial adapter rank: 16.
- Output: a PEFT adapter plus evaluation metrics.

The Unsloth checkpoint is the 4-bit training representation of the Qwen3-14B
instruction-tuned model, not the Qwen3-14B-Base checkpoint. This matches the
model family used by the current `Qwen3-14B-Q4_K_M.gguf` installation.

## Hardware and environment

The target machine has an RTX 4090 Laptop GPU with 16 GB VRAM. Qwen's Unsloth
guide documents Qwen3-14B QLoRA on 16 GB GPUs, but available VRAM, context length,
and other running applications affect the actual margin. Start with a 2K sequence
length, micro-batch size 1, gradient accumulation 8, and gradient checkpointing.

Install training dependencies in a dedicated environment. Do not install them into
the application's `.venv`, which contains the existing CUDA 12.6 llama.cpp runtime.

Unsloth supports Windows, although its documentation recommends Linux. The first
local setup should verify the exact Windows/PyTorch/CUDA dependency combination
before downloading the full training checkpoint. If native Windows installation
is unstable, use a dedicated WSL2 environment rather than changing the application
environment.

## Dataset

See [data/README.md](data/README.md). Training data must be curated deliberately.
The trainer never reads Oblivion's SQLite database or uploads conversation history.
Keep `train.jsonl` and `eval.jsonl` local and untracked.

## Install

Create an isolated environment from the repository root:

```powershell
py -3.11 -m venv .training-venv
.\.training-venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install unsloth
```

Verify CUDA before training:

```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

## Train

After preparing the two local JSONL files:

```powershell
python training/train_qlora.py --train training/data/train.jsonl --eval training/data/eval.jsonl
```

The default output is `training/output/oblivion-qwen3-14b`. The adapter is saved
under `adapter/`; trainer checkpoints and `evaluation.json` are retained alongside it.

## Important boundaries

- Training is not run automatically during application startup.
- No private conversation history is exported or uploaded automatically.
- The first adapter is experimental and must be compared against the unchanged base
  model on a fixed evaluation set.
- Do not activate an adapter solely because training loss decreases. Check for
  generic phrasing, repetitive questions, sycophancy, hallucinated personal history,
  reasoning regressions, and loss of the model's existing capabilities.
- Runtime integration and GGUF export are a separate step. The current app continues
  to use its original GGUF until the adapter has passed evaluation and conversion.
