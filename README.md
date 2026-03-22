# Training Pipeline

LoRA fine-tuning pipeline for teaching LLMs to generate valid grid-based floor plans. Uses curriculum learning (SFT) followed by reinforcement learning with verifiable rewards (RLVR).

## Quick Start

All commands run from the project root.

```bash
# 1. Generate synthetic training data
python -m gridplan_train.datagen configs/stage_b_sft.yaml

# 2. Train (SFT with LoRA)
python -m gridplan_train.sft --config configs/stage_b_sft.yaml

# 3. Run inference to validate
python -m gridplan_train.infer --config configs/stage_b_sft.yaml

# 4. RLVR (optional, improves constraint satisfaction)
python -m gridplan_train.rlvr --config configs/stage_b_rlvr.yaml
```

## Configuration

Each experiment is defined by a single YAML file. The config describes both data generation and training:

```yaml
experiment:
  name: stage_b_types_doors_windows
  seed: 42

data:
  count: 500
  output: data/stage_b.jsonl

  stage:
    use_generic_codes: false    # true = SPC_N, false = real types (BDR_1, KIT_1)
    include_doors: true
    include_windows: true
    include_connectivity: true
    partition_method: corridor   # bsp | corridor

  grid:
    rows: [8, 15]               # [min, max], randomized per sample
    cols: [8, 15]
    num_rooms: [3, 9]           # rooms excluding circulation

sft:
  model: Qwen/Qwen3.5-4B
  adapter: checkpoints/stage_a   # merge existing adapter before training
  output: checkpoints/stage_b
  lora:
    r: 16
    alpha: 32
    target_modules: [q_proj, k_proj, v_proj, o_proj]
  training:
    epochs: 3
    batch_size: 1
    grad_accum: 8
    lr: 2.0e-4
    report_to: wandb
```

See `configs/` for full examples.

## Curriculum

Training follows a staged curriculum. Each stage builds on the previous one by merging the adapter and training a new LoRA on top.

| Stage | What it teaches | Output sections | Codes |
|-------|----------------|-----------------|-------|
| A | Format, coverage, contiguity | LAYOUT | SPC_1, SPC_2, ... |
| B | Real space types, doors, windows | LAYOUT, DOORS, WINDOWS | BDR_1, COR_1, KIT_1, ... |
| RLVR | Constraint satisfaction consistency | (same as B) | (same as B) |

Adding a new stage = write a new YAML config. No Python changes needed.

## File Structure

```
src/gridplan_train/
  config.py           # Pydantic experiment config schema
  datagen.py          # Unified synthetic data generator
  sft.py              # LoRA SFT training (trl.SFTTrainer)
  rlvr.py             # RLVR training (trl.GRPOTrainer)
  infer.py            # Inference + structural validation
  rewards.py          # Reward functions for RLVR
  synth_gen.py        # BSP/corridor partitioning, Region class
  text_parser.py      # Text grid <-> JSON conversion
  prompt_template.py  # Prompt generation from EvalConfig
  configs/            # Experiment YAML configs
    stage_a_sft.yaml
    stage_b_sft.yaml
    stage_b_rlvr.yaml
  data/               # Generated training data (JSONL)
  checkpoints/        # Saved LoRA adapters
```

## CLI Reference

### Data Generation

```bash
python -m gridplan_train.datagen <config.yaml> [--seed N] [--preview N]
```

Generates synthetic floor plans as JSONL. The `data.stage` flags in the config control what features are included. `--preview N` prints N examples to stdout.

### SFT Training

```bash
python -m gridplan_train.sft --config <config.yaml> [--model M] [--adapter A] [--output O]
```

LoRA SFT with completion-only loss. CLI flags override config values. The experiment YAML is copied into the output directory for reproducibility.

### RLVR Training

```bash
python -m gridplan_train.rlvr --config <config.yaml> [--model M] [--adapter A] [--output O]
```

GRPO with custom reward functions. Generates K completions per prompt, scores each with the reward functions, updates policy. Reward weights are configured in the YAML.

### Inference

```bash
python -m gridplan_train.infer --config <config.yaml> [--rows N] [--cols N] [--num-samples N] [--temperature T]
```

Generates layouts and validates: coverage, overlaps, contiguity, door validity, window validity.

## Hardware

Tested on:
- **Apple Silicon (MPS)**: bf16 for SFT, fp32 for RLVR. Gradient checkpointing required for 4B models.
- **CUDA**: bf16 for both SFT and RLVR. Significantly faster.

## Dependencies

```
torch
transformers
peft
trl
datasets
pyyaml
```

Optional: `wandb` or `tensorboard` for experiment tracking.

## Reward Functions

RLVR uses these reward signals (all deterministic, no LLM judge):

| Reward | Range | Description |
|--------|-------|-------------|
| coverage | 0-1 | Fraction of grid cells allocated |
| overlap | 0/1 | No overlapping cell assignments |
| presence | 0-1 | Fraction of required spaces present |
| contiguity | 0-1 | Fraction of spaces forming connected regions |
| combined | 0-3 | `coverage * (overlap + presence + contiguity)` |

The `combined` reward uses coverage as a gate to prevent the model from sacrificing coverage to satisfy other constraints. Weights are configurable per experiment.
