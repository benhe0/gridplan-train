"""Inference script for fine-tuned floor plan models.

Loads a base model + LoRA adapter and generates layouts from prompts.
Validates outputs for structural correctness.

Usage:
    python -m gridplan_train.infer --config configs/stage_b_sft.yaml
    python -m gridplan_train.infer --config configs/stage_b_sft.yaml --rows 10 --cols 10
"""

from __future__ import annotations

import argparse
import random
import re
from collections import defaultdict

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from gridplan_train.config import load_experiment_config
from gridplan_train.datagen import SYSTEM_PROMPT, build_prompt


def load_model(model_id: str, adapter_path: str | None = None):
    """Load base model + optional LoRA adapter."""
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float32 if device == "mps" else torch.bfloat16

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=dtype, trust_remote_code=True, device_map=device)

    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()
        print(f"Loaded adapter from {adapter_path}")

    model.eval()
    return model, tokenizer, device


def generate(
    model, tokenizer, prompt: str, device: str,
    max_new_tokens: int = 4096, temperature: float = 0.7, top_p: float = 0.9,
) -> str:
    """Generate a completion for the given prompt."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=False)
    inputs = tokenizer(text, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs, max_new_tokens=max_new_tokens,
            temperature=temperature, top_p=top_p,
            do_sample=temperature > 0)

    generated = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True)


def validate_layout(text: str, expected_rows: int, expected_cols: int) -> dict:
    """Validate a generated layout for structural correctness."""
    cell_pattern = re.compile(r"\((\d+);(\d+)\)(\w+)")
    door_pattern = re.compile(
        r"\((\d+);(\d+)\)(\w+)\s*-\s*\((\d+);(\d+)\)(\w+)")
    window_pattern = re.compile(
        r"\((\d+);(\d+)\)(top|right|bottom|left)", re.IGNORECASE)

    # Parse layout cells only (avoid DOORS section)
    layout_text = text.split("DOORS:")[0] if "DOORS:" in text else text

    cells = {}
    overlaps = 0
    for m in cell_pattern.finditer(layout_text):
        r, c, code = int(m.group(1)), int(m.group(2)), m.group(3)
        key = (r, c)
        if key in cells:
            overlaps += 1
        cells[key] = code

    expected_total = expected_rows * expected_cols
    coverage = len(cells) / expected_total if expected_total > 0 else 0

    # Contiguity
    by_code = defaultdict(set)
    for (r, c), code in cells.items():
        by_code[code].add((r, c))

    non_contiguous = []
    for code, cell_set in by_code.items():
        start = next(iter(cell_set))
        visited = set()
        queue = [start]
        while queue:
            curr = queue.pop()
            if curr in visited:
                continue
            visited.add(curr)
            r, c = curr
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nb = (r + dr, c + dc)
                if nb in cell_set and nb not in visited:
                    queue.append(nb)
        if visited != cell_set:
            non_contiguous.append(code)

    # Bounds
    out_of_bounds = sum(1 for r, c in cells
                        if r < 0 or r >= expected_rows
                        or c < 0 or c >= expected_cols)

    # Doors
    doors_text = text.split("DOORS:")[1].split("WINDOWS:")[0] if "DOORS:" in text else ""
    doors = list(door_pattern.finditer(doors_text))
    valid_doors = sum(
        1 for m in doors
        if abs(int(m.group(1)) - int(m.group(4))) + abs(int(m.group(2)) - int(m.group(5))) == 1
        and m.group(3) != m.group(6))

    # Windows
    windows_text = text.split("WINDOWS:")[1] if "WINDOWS:" in text else ""
    windows = list(window_pattern.finditer(windows_text))
    valid_windows = sum(
        1 for m in windows
        if (int(m.group(1)) == 0 and m.group(3).lower() == "top")
        or (int(m.group(1)) == expected_rows - 1 and m.group(3).lower() == "bottom")
        or (int(m.group(2)) == 0 and m.group(3).lower() == "left")
        or (int(m.group(2)) == expected_cols - 1 and m.group(3).lower() == "right"))

    return {
        "coverage": coverage,
        "overlaps": overlaps,
        "num_spaces": len(by_code),
        "space_ids": sorted(by_code.keys()),
        "non_contiguous": non_contiguous,
        "out_of_bounds": out_of_bounds,
        "doors": len(doors),
        "valid_doors": valid_doors,
        "windows": len(windows),
        "valid_windows": valid_windows,
        "valid": (
            coverage == 1.0
            and overlaps == 0
            and len(non_contiguous) == 0
            and out_of_bounds == 0
        ),
    }


def main():
    parser = argparse.ArgumentParser(description="Inference for floor plan model")
    parser.add_argument("--config", required=True,
                        help="Path to experiment YAML")
    parser.add_argument("--model", default=None, help="Override model")
    parser.add_argument("--adapter", default=None, help="Override adapter path")
    parser.add_argument("--rows", type=int, default=None, help="Override rows")
    parser.add_argument("--cols", type=int, default=None, help="Override cols")
    parser.add_argument("--num-samples", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=99)
    args = parser.parse_args()

    exp = load_experiment_config(args.config)

    # Determine model and adapter
    if exp.sft:
        model_id = args.model or exp.sft.model
        adapter_path = args.adapter if args.adapter is not None else exp.sft.output
    elif exp.rlvr:
        model_id = args.model or exp.rlvr.model
        adapter_path = args.adapter if args.adapter is not None else exp.rlvr.output
    else:
        model_id = args.model or "Qwen/Qwen3.5-4B"
        adapter_path = args.adapter

    model, tokenizer, device = load_model(model_id, adapter_path)

    # Override grid ranges if specified
    cfg = exp.data
    if args.rows:
        cfg.grid.rows = (args.rows, args.rows)
    if args.cols:
        cfg.grid.cols = (args.cols, args.cols)

    rng = random.Random(args.seed)

    # Build a prompt
    prompt_text, meta = build_prompt(cfg, rng)
    rows, cols = meta["rows"], meta["cols"]

    print(f"=== Prompt ({rows}x{cols}) ===")
    print(prompt_text)
    print()

    for i in range(args.num_samples):
        print(f"=== Sample {i + 1}/{args.num_samples} ===")
        output = generate(
            model, tokenizer, prompt_text, device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature)
        print(output)
        print()

        result = validate_layout(output, rows, cols)
        status = "PASS" if result["valid"] else "FAIL"
        print(f"[{status}] coverage={result['coverage']:.0%} "
              f"overlaps={result['overlaps']} "
              f"spaces={result['num_spaces']} ({', '.join(result['space_ids'])}) "
              f"non_contiguous={result['non_contiguous']} "
              f"doors={result['valid_doors']}/{result['doors']} "
              f"windows={result['valid_windows']}/{result['windows']} "
              f"oob={result['out_of_bounds']}")
        print()


if __name__ == "__main__":
    main()
