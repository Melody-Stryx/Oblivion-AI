from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from oblivion.resource_manager import ResourceManager


def load_examples(path: Path) -> Dataset:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        if item.get("approved") is not True:
            raise ValueError(f"Line {line_no} is not explicitly approved for training.")
        prompt = str(item.get("prompt", "")).strip()
        completion = str(item.get("completion", "")).strip()
        if not prompt or not completion:
            raise ValueError(f"Line {line_no} needs non-empty prompt and completion fields.")
        rows.append({"text": f"### User:\n{prompt}\n\n### Assistant:\n{completion}"})
    if len(rows) < 20:
        raise ValueError("Provide at least 20 reviewed examples before training.")
    return Dataset.from_list(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate a reviewed Oblivion LoRA adapter.")
    parser.add_argument("--dataset", type=Path, required=True, help="Reviewed JSONL with prompt and completion fields.")
    parser.add_argument("--base-model", required=True, help="Hugging Face causal language model ID or local path.")
    parser.add_argument("--output", type=Path, default=Path("training-output/oblivion-adapter"))
    parser.add_argument("--epochs", type=float, default=2.0)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this training pipeline.")
    snapshot = ResourceManager().snapshot()
    policy = ResourceManager.decide(snapshot, cloud_available=False)
    if policy.mode != "local":
        raise RuntimeError(f"Training refused to protect the active workload: {policy.reason}.")
    data = load_examples(args.dataset).train_test_split(test_size=0.15, seed=42)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, quantization_config=quant, device_map="auto"
    )
    model.config.use_cache = False
    output = args.output.resolve()
    candidate = output.with_name(output.name + ".candidate")
    if candidate.exists():
        shutil.rmtree(candidate)
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=data["train"],
        eval_dataset=data["test"],
        peft_config=LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
        args=SFTConfig(
            output_dir=str(candidate),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=8,
            learning_rate=2e-4,
            fp16=True,
            logging_steps=5,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            report_to="none",
        ),
    )
    with trainer.model.disable_adapter():
        baseline = float(trainer.evaluate()["eval_loss"])
    trainer.train()
    trained = float(trainer.evaluate()["eval_loss"])
    if not trained < baseline:
        shutil.rmtree(candidate, ignore_errors=True)
        raise RuntimeError(
            f"Candidate rejected: validation loss did not improve (baseline={baseline:.4f}, candidate={trained:.4f})."
        )
    trainer.save_model(str(candidate))
    tokenizer.save_pretrained(str(candidate))
    if output.exists():
        shutil.rmtree(output)
    candidate.rename(output)
    print(f"Accepted adapter: {output}")
    print(f"Validation loss: {baseline:.4f} -> {trained:.4f}")
    print("The adapter is not activated automatically. Evaluate it before deployment.")


if __name__ == "__main__":
    main()
