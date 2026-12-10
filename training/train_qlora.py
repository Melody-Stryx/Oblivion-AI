from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "unsloth/Qwen3-14B-unsloth-bnb-4bit"
MAX_SEQUENCE_LENGTH = 2048


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            if not raw_line.strip():
                continue
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc

            messages = record.get("messages") if isinstance(record, dict) else None
            if not isinstance(messages, list) or len(messages) < 2:
                raise ValueError(
                    f"{path}:{line_number}: expected a messages array with at least "
                    "one user message and one assistant response"
                )

            previous_role = None
            has_user = False
            has_assistant = False
            for index, message in enumerate(messages):
                if not isinstance(message, dict):
                    raise ValueError(f"{path}:{line_number}: message {index} is not an object")
                role = message.get("role")
                content = message.get("content")
                if role not in {"system", "user", "assistant"}:
                    raise ValueError(
                        f"{path}:{line_number}: unsupported role {role!r} in message {index}"
                    )
                if not isinstance(content, str) or not content.strip():
                    raise ValueError(
                        f"{path}:{line_number}: message {index} has empty or invalid content"
                    )
                if role == "user":
                    has_user = True
                elif role == "assistant":
                    has_assistant = True
                if role == previous_role:
                    raise ValueError(
                        f"{path}:{line_number}: messages must alternate roles; "
                        f"consecutive {role!r} messages are not supported"
                    )
                if role == "system" and index != 0:
                    raise ValueError(
                        f"{path}:{line_number}: a system message is only allowed at the start"
                    )
                previous_role = role

            if not has_user or not has_assistant or messages[-1]["role"] != "assistant":
                raise ValueError(
                    f"{path}:{line_number}: each record must contain user and assistant "
                    "messages and end with an assistant response"
                )
            records.append(record)

    if not records:
        raise ValueError(f"No training examples found in {path}")
    return records


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train an Oblivion QLoRA adapter for Qwen3-14B."
    )
    parser.add_argument("--train", type=Path, required=True, help="Training JSONL file")
    parser.add_argument("--eval", type=Path, required=True, help="Held-out evaluation JSONL file")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("training/output/oblivion-qwen3-14b"),
        help="Directory for the adapter and trainer checkpoints",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model ID")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--max-length", type=int, default=MAX_SEQUENCE_LENGTH)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    args = parser.parse_args()

    if args.max_length < 256 or args.max_length > 8192:
        parser.error("--max-length must be between 256 and 8192")
    if args.epochs <= 0 or args.learning_rate <= 0:
        parser.error("--epochs and --learning-rate must be positive")
    if args.rank not in {8, 16, 32, 64}:
        parser.error("--rank must be one of 8, 16, 32, or 64")

    try:
        train_records = load_jsonl(args.train)
        eval_records = load_jsonl(args.eval)
    except (OSError, ValueError) as exc:
        print(f"Dataset validation failed: {exc}", file=sys.stderr)
        return 2

    if len(train_records) < 20:
        print(
            f"Refusing to train on only {len(train_records)} examples. "
            "Prepare a meaningful, reviewed dataset first (at least 20 examples "
            "for a smoke test; substantially more are recommended for useful adaptation).",
            file=sys.stderr,
        )
        return 2
    if len(eval_records) < 5:
        print(
            "The held-out evaluation set must contain at least 5 examples.",
            file=sys.stderr,
        )
        return 2

    train_fingerprints = {
        json.dumps(record["messages"], ensure_ascii=False, sort_keys=True)
        for record in train_records
    }
    eval_fingerprints = {
        json.dumps(record["messages"], ensure_ascii=False, sort_keys=True)
        for record in eval_records
    }
    overlap = train_fingerprints & eval_fingerprints
    if overlap:
        print(
            f"Dataset validation failed: {len(overlap)} exact examples appear in both "
            "training and evaluation sets.",
            file=sys.stderr,
        )
        return 2

    import torch
    from unsloth import FastLanguageModel
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. QLoRA training requires an NVIDIA GPU.")

    print(f"Base model: {args.model}")
    print(f"Training examples: {len(train_records)}")
    print(f"Evaluation examples: {len(eval_records)}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GiB")
    print(f"Sequence length: {args.max_length}")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_length,
        load_in_4bit=True,
        full_finetuning=False,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.rank,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=args.rank * 2,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
        use_rslora=False,
        loftq_config=None,
    )

    train_dataset = Dataset.from_list(train_records)
    eval_dataset = Dataset.from_list(eval_records)

    use_bf16 = bool(torch.cuda.is_bf16_supported())
    args.output.mkdir(parents=True, exist_ok=True)

    training_config = SFTConfig(
        output_dir=str(args.output / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        warmup_ratio=0.05,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        optim="adamw_8bit",
        logging_steps=1,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=use_bf16,
        fp16=not use_bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=args.max_length,
        packing=False,
        assistant_only_loss=True,
        report_to="none",
        seed=3407,
        data_seed=3407,
        dataloader_num_workers=0,
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=training_config,
    )
    trainer.train()

    adapter_dir = args.output / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    metrics = trainer.evaluate()
    (args.output / "evaluation.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Adapter saved to: {adapter_dir}")
    print(f"Evaluation metrics saved to: {args.output / 'evaluation.json'}")
    print(
        "This produces a PEFT adapter only. It does not replace Oblivion's live model. "
        "Run the separate evaluation and GGUF integration process before activation."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
