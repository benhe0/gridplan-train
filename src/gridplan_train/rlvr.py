"""RLVR training script using GRPO (Group Relative Policy Optimization).

Uses trl.GRPOTrainer with custom reward functions that score
generated floor plans via constraint checking.

Usage:
    python -m gridplan_train.rlvr --config configs/stage_b_rlvr.yaml
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from gridplan_train.config import load_experiment_config
from gridplan_train.datagen import SYSTEM_PROMPT, build_prompt
from gridplan_train.rewards import REWARD_FUNCTIONS


def make_prompt_dataset(exp) -> Dataset:
    """Generate a dataset of prompts for GRPO training."""
    cfg = exp.data
    num_prompts = exp.rlvr.grpo.num_prompts
    rng = random.Random(exp.experiment.seed)

    records = []
    for _ in range(num_prompts):
        prompt_text, _ = build_prompt(cfg, rng)
        records.append({
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt_text},
            ],
        })

    return Dataset.from_list(records)


def detect_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    parser = argparse.ArgumentParser(description="RLVR training with GRPO")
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
    if exp.rlvr is None:
        print("Error: No 'rlvr' section in config.")
        return

    rlvr = exp.rlvr
    model_id = args.model or rlvr.model
    adapter_path = args.adapter if args.adapter is not None else rlvr.adapter
    output_dir = args.output or rlvr.output

    device = detect_device()
    print(f"Device: {device}")

    # ---- Load model ----
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=dtype,
        trust_remote_code=True, device_map=device)

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ---- Merge existing adapter if provided ----
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()
        print(f"Merged adapter from {adapter_path}")

    # ---- LoRA config ----
    lora_config = LoraConfig(
        r=rlvr.lora.r,
        lora_alpha=rlvr.lora.alpha,
        lora_dropout=rlvr.lora.dropout,
        target_modules=rlvr.lora.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # ---- Dataset ----
    dataset = make_prompt_dataset(exp)
    print(f"Generated {len(dataset)} prompts")

    # ---- Build reward function list from config weights ----
    reward_funcs = []
    reward_weights = []
    for name, weight in rlvr.reward_weights.items():
        if name in REWARD_FUNCTIONS:
            reward_funcs.append(REWARD_FUNCTIONS[name])
            reward_weights.append(weight)

    # ---- GRPO config ----
    t = rlvr.training
    grpo = rlvr.grpo
    grpo_config = GRPOConfig(
        output_dir=output_dir,
        num_train_epochs=t.epochs,
        per_device_train_batch_size=t.batch_size,
        gradient_accumulation_steps=t.grad_accum,
        learning_rate=t.lr,
        num_generations=grpo.num_generations,
        max_completion_length=grpo.max_completion_length,
        temperature=grpo.temperature,
        reward_weights=reward_weights,
        scale_rewards="group",
        logging_steps=t.logging_steps,
        save_steps=t.save_steps,
        save_total_limit=2,
        report_to=t.report_to,
        dataloader_pin_memory=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=(device == "cuda"),
        fp16=False,
        log_completions=True,
        num_completions_to_print=1,
    )

    # ---- Trainer ----
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_funcs,
        args=grpo_config,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
    )

    print("Starting RLVR training...")
    trainer.train()

    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Save config for reproducibility
    config_path = Path(args.config)
    dest = Path(output_dir) / "experiment_config.yaml"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, dest)

    print(f"Adapter saved to {output_dir}")


if __name__ == "__main__":
    main()
