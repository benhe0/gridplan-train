"""LoRA SFT training script for grid-based floor plan generation.

Uses trl.SFTTrainer with completion-only loss masking.
Designed for Apple Silicon (MPS backend) with Qwen3 models.

Usage:
    python -m gridplan_train.sft --config configs/stage_b_sft.yaml
    python -m gridplan_train.sft --config configs/stage_b_sft.yaml --model Qwen/Qwen3.5-2B
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from gridplan_train.config import load_experiment_config


def load_jsonl(path: str) -> Dataset:
    """Load JSONL chat-format dataset."""
    records = []
    with open(path) as f:
        for line in f:
            records.append(json.loads(line))
    return Dataset.from_list(records)


def detect_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    parser = argparse.ArgumentParser(
        description="LoRA SFT for floor plan generation")
    parser.add_argument("--config", required=True,
                        help="Path to experiment YAML")
    parser.add_argument("--model", default=None,
                        help="Override model from config")
    parser.add_argument("--adapter", default=None,
                        help="Override adapter path from config")
    parser.add_argument("--output", default=None,
                        help="Override output dir from config")
    args = parser.parse_args()

    exp = load_experiment_config(args.config)
    if exp.sft is None:
        print("Error: No 'sft' section in config.")
        return

    sft = exp.sft
    model_id = args.model or sft.model
    adapter_path = args.adapter if args.adapter is not None else sft.adapter
    output_dir = args.output or sft.output

    device = detect_device()
    print(f"Device: {device}")
    print(f"Model: {model_id}")
    print(f"Data: {exp.data.output}")

    # ---- Load tokenizer ----
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ---- Load dataset ----
    dataset = load_jsonl(exp.data.output)
    print(f"Loaded {len(dataset)} examples")

    if sft.val_split > 0:
        split = dataset.train_test_split(test_size=sft.val_split, seed=42)
        train_dataset = split["train"]
        eval_dataset = split["test"]
        print(f"Train: {len(train_dataset)}, Val: {len(eval_dataset)}")
    else:
        train_dataset = dataset
        eval_dataset = None

    # ---- Load model ----
    dtype = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=dtype, trust_remote_code=True, device_map=device)

    # ---- Merge existing adapter if provided ----
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()
        print(f"Merged adapter from {adapter_path}")

    # ---- LoRA config ----
    lora_config = LoraConfig(
        r=sft.lora.r,
        lora_alpha=sft.lora.alpha,
        lora_dropout=sft.lora.dropout,
        target_modules=sft.lora.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # ---- SFT config ----
    t = sft.training
    sft_config = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=t.epochs,
        per_device_train_batch_size=t.batch_size,
        per_device_eval_batch_size=t.batch_size,
        gradient_accumulation_steps=t.grad_accum,
        learning_rate=t.lr,
        warmup_ratio=t.warmup_ratio,
        lr_scheduler_type="cosine",
        bf16=True,
        logging_steps=t.logging_steps,
        save_steps=t.save_steps,
        save_total_limit=3,
        eval_strategy="steps" if eval_dataset else "no",
        eval_steps=t.save_steps if eval_dataset else None,
        report_to=t.report_to,
        dataloader_pin_memory=False,
        max_length=sft.max_length,
        completion_only_loss=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    # ---- Trainer ----
    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
    )

    trainer.model.print_trainable_parameters()

    # ---- Train ----
    print("Starting training...")
    trainer.train()

    # ---- Save ----
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Save experiment config alongside checkpoint for reproducibility
    config_path = Path(args.config)
    dest = Path(output_dir) / "experiment_config.yaml"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, dest)

    print(f"Adapter saved to {output_dir}")


if __name__ == "__main__":
    main()
