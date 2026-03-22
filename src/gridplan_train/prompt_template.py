"""Standalone prompt template generator for training.

Generates prompts from gridplan-eval config YAML files.
Produces the text grid format instructions (LAYOUT/DOORS/WINDOWS).
No prompt-ui dependencies.
"""

from __future__ import annotations

from gridplan_eval.config.schema import (
    EvalConfig,
    SpaceConfig,
    ConnectionType,
    extract_type_from_instance_id,
)
from gridplan_eval.config.loader import load_config


SYSTEM_PROMPT = (
    "You are an expert architectural designer specializing in space planning "
    "and layout optimization on grid-based floor plans."
)


def generate_prompt(config: EvalConfig | str) -> str:
    """Generate a training prompt from an EvalConfig or YAML path.

    Args:
        config: EvalConfig instance or path to YAML config file.

    Returns:
        Complete prompt string for the user message.
    """
    if isinstance(config, str):
        config = load_config(config)

    parts = [
        _grid_section(config),
        _spaces_section(config),
        _connectivity_section(config),
        _constraints_section(),
        _window_section(config),
        _output_format_section(),
    ]

    return "\n\n".join(parts)


def _grid_section(config: EvalConfig) -> str:
    rows = config.grid.height
    cols = config.grid.width
    total = rows * cols
    return (
        f"## Grid\n"
        f"- Size: {rows} rows x {cols} columns\n"
        f"- Total cells: {total}\n"
        f"- You must allocate ALL {total} cells — no cell may be left empty."
    )


def _spaces_section(config: EvalConfig) -> str:
    lines = [
        "## Required Spaces\n",
        "| Space ID | Type | Constraints |",
        "|----------|------|-------------|",
    ]

    for instance_id, space_cfg in config.spaces.items():
        constraints = _format_constraints(space_cfg)
        space_type = extract_type_from_instance_id(instance_id)
        lines.append(f"| {instance_id} | {space_type} | {constraints} |")

    return "\n".join(lines)


def _format_constraints(cfg: SpaceConfig) -> str:
    parts = []
    if cfg.contiguous:
        parts.append("contiguous")
    if cfg.min_area is not None:
        parts.append(f"min_area={cfg.min_area}")
    if cfg.max_area is not None:
        parts.append(f"max_area={cfg.max_area}")
    if cfg.facade_access:
        parts.append(f"facade={cfg.facade_access}")
    if cfg.min_width is not None:
        parts.append(f"min_width={cfg.min_width}")
    if cfg.shape:
        parts.append(f"shape={cfg.shape}")
    return ", ".join(parts) if parts else "-"


def _connectivity_section(config: EvalConfig) -> str:
    rules = config.get_connectivity_rules()
    if not rules:
        return "## Connectivity\nNo connectivity requirements."

    symbols = {
        ConnectionType.DOOR_TO: ("door_to", "must have a door connection"),
        ConnectionType.ADJACENT_TO: ("adjacent_to", "must share a boundary edge"),
        ConnectionType.AVOID: ("avoid", "must NOT share any boundary edge"),
    }

    lines = ["## Connectivity\n"]
    for rule in rules:
        keyword, desc = symbols.get(rule.relation, (str(rule.relation), ""))
        lines.append(f"- {rule.source} {keyword} {rule.target} ({desc})")

    return "\n".join(lines)


def _constraints_section() -> str:
    return (
        "## General Constraints\n"
        "- Every cell must be allocated to exactly one space.\n"
        "- Spaces marked contiguous must form a single connected region (4-connected).\n"
        "- Doors connect two adjacent cells belonging to different spaces.\n"
        "- All spaces must be reachable from each other via doors (global connectivity)."
    )


def _window_section(config: EvalConfig) -> str:
    rows = config.grid.height
    cols = config.grid.width
    return (
        "## Window Placement\n"
        "Place windows on perimeter cell edges using architectural judgement.\n"
        "- Windows may ONLY be on cells at the grid boundary.\n"
        f"- Top edge: row 0. Bottom edge: row {rows - 1}.\n"
        f"- Left edge: column 0. Right edge: column {cols - 1}.\n"
        "- Valid edges: top, right, bottom, left."
    )


def _output_format_section() -> str:
    return (
        "## Output Format\n"
        "Respond with LAYOUT, DOORS, and WINDOWS sections.\n\n"
        "### LAYOUT\n"
        "One cell per entry as `(row;col)space_id`, row-major order:\n"
        "```\n"
        "LAYOUT:\n"
        "(0;0)bedroom_1 (0;1)bedroom_1 (0;2)kitchen_1 ...\n"
        "(1;0)bedroom_1 (1;1)bedroom_1 (1;2)kitchen_1 ...\n"
        "```\n\n"
        "### DOORS\n"
        "One door per line — a pair of adjacent cells with their space IDs:\n"
        "```\n"
        "DOORS:\n"
        "(1;1)bedroom_1 - (1;2)circulation_1\n"
        "```\n\n"
        "### WINDOWS\n"
        "One window per line as `(row;col)edge`:\n"
        "```\n"
        "WINDOWS:\n"
        "(0;0)top\n"
        "(0;1)top\n"
        "```"
    )


def format_chat_messages(
    prompt: str,
    response_text: str,
    system: str = SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """Format a prompt + response as chat messages for SFT training.

    Args:
        prompt: The user prompt (from generate_prompt).
        response_text: The model's text grid response.
        system: System message.

    Returns:
        List of chat message dicts with role/content.
    """
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": response_text},
    ]
