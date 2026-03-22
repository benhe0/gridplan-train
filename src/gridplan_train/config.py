"""Experiment configuration schema.

A single YAML file fully describes a training experiment:
data generation parameters, training hyperparameters, and model config.

Usage:
    from gridplan_train.config import load_experiment_config
    cfg = load_experiment_config("configs/stage_b_sft.yaml")
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, model_validator


# ---------------------------------------------------------------------------
# Sub-configs
# ---------------------------------------------------------------------------

class ExperimentMeta(BaseModel):
    """Experiment metadata."""
    name: str
    description: str = ""
    seed: int = 42


class StageConfig(BaseModel):
    """What features this training stage includes."""
    use_generic_codes: bool = True
    include_doors: bool = False
    include_windows: bool = False
    include_connectivity: bool = False
    partition_method: str = "bsp"  # "bsp" | "corridor"


class GridRangeConfig(BaseModel):
    """Randomized grid parameters. Ranges as [min, max]."""
    rows: tuple[int, int] = (6, 15)
    cols: tuple[int, int] = (6, 15)
    num_spaces: tuple[int, int] | None = (3, 10)
    num_rooms: tuple[int, int] | None = None


class SpaceTypeEntry(BaseModel):
    """A space type with its short code."""
    type: str
    code: str


class CorridorConfig(BaseModel):
    """Corridor partition settings."""
    width: int = 2
    type: str = "circulation"


class WindowConfig(BaseModel):
    """Window generation settings."""
    min_count: int = 3
    max_count: int = 15


class DataConfig(BaseModel):
    """Data generation configuration."""
    count: int = 500
    output: str = "data/train.jsonl"
    format: str = "chat"
    max_attempts_per_sample: int = 20

    stage: StageConfig = Field(default_factory=StageConfig)
    grid: GridRangeConfig = Field(default_factory=GridRangeConfig)
    space_types: list[SpaceTypeEntry] | None = None
    corridor: CorridorConfig = Field(default_factory=CorridorConfig)
    windows: WindowConfig = Field(default_factory=WindowConfig)


class LoRAConfig(BaseModel):
    """LoRA adapter configuration."""
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str] = Field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])


class SFTTrainingParams(BaseModel):
    """SFT training hyperparameters."""
    epochs: int = 3
    batch_size: int = 1
    grad_accum: int = 8
    lr: float = 2e-4
    warmup_ratio: float = 0.05
    logging_steps: int = 10
    save_steps: int = 100
    report_to: str = "none"


class SFTConfig(BaseModel):
    """SFT training configuration."""
    model: str = "Qwen/Qwen3.5-4B"
    adapter: str | None = None
    max_length: int = 4096
    val_split: float = 0.05

    lora: LoRAConfig = Field(default_factory=LoRAConfig)
    training: SFTTrainingParams = Field(default_factory=SFTTrainingParams)
    output: str = "checkpoints/sft"


class GRPOParams(BaseModel):
    """GRPO-specific parameters."""
    num_prompts: int = 200
    num_generations: int = 4
    max_completion_length: int = 2048
    temperature: float = 0.7


class RLVRTrainingParams(BaseModel):
    """RLVR training hyperparameters."""
    epochs: int = 1
    batch_size: int = 1
    grad_accum: int = 4
    lr: float = 5e-5
    logging_steps: int = 1
    save_steps: int = 25
    report_to: str = "tensorboard"


class RLVRConfig(BaseModel):
    """RLVR training configuration."""
    model: str = "Qwen/Qwen3.5-4B"
    adapter: str | None = None

    lora: LoRAConfig = Field(default_factory=LoRAConfig)
    grpo: GRPOParams = Field(default_factory=GRPOParams)
    training: RLVRTrainingParams = Field(default_factory=RLVRTrainingParams)

    reward_weights: dict[str, float] = Field(default_factory=lambda: {
        "combined": 1.0,
        "coverage": 0.0,
        "overlap": 0.0,
        "presence": 0.0,
        "contiguity": 0.0,
    })
    output: str = "checkpoints/rlvr"


# ---------------------------------------------------------------------------
# Top-level config
# ---------------------------------------------------------------------------

class ExperimentConfig(BaseModel):
    """Top-level experiment configuration.

    A single YAML file maps to this model.
    Only `experiment` and `data` are required.
    Include `sft` and/or `rlvr` sections as needed.
    """
    experiment: ExperimentMeta
    data: DataConfig = Field(default_factory=DataConfig)
    sft: SFTConfig | None = None
    rlvr: RLVRConfig | None = None

    @model_validator(mode="after")
    def validate_stage_grid(self) -> "ExperimentConfig":
        stage = self.data.stage
        grid = self.data.grid
        if stage.use_generic_codes and grid.num_spaces is None:
            raise ValueError(
                "data.grid.num_spaces is required when use_generic_codes=true")
        if not stage.use_generic_codes and grid.num_rooms is None:
            raise ValueError(
                "data.grid.num_rooms is required when use_generic_codes=false")
        return self


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def load_experiment_config(path: str | Path) -> ExperimentConfig:
    """Load and validate experiment config from YAML."""
    path = Path(path)
    with open(path) as f:
        raw = yaml.safe_load(f)
    return ExperimentConfig.model_validate(raw)
