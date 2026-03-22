"""Unified synthetic data generator for all training stages.

Replaces stage_a.py and stage_b.py with a single config-driven generator.
Stage behavior is controlled by the StageConfig flags in the experiment YAML.

Usage:
    python -m gridplan_train.datagen configs/stage_b_sft.yaml
    python -m gridplan_train.datagen configs/stage_a_sft.yaml --seed 123
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from gridplan_train.config import DataConfig, StageConfig, load_experiment_config
from gridplan_train.synth_gen import (
    bsp_partition,
    corridor_partition,
    build_adjacency_graph,
    derive_windows,
    Region,
)


SYSTEM_PROMPT = (
    "You are an expert architectural designer specializing in space planning "
    "and layout optimization on grid-based floor plans."
)

# Default space type pool: (type_name, short_code)
DEFAULT_SPACE_TYPES: list[tuple[str, str]] = [
    ("open_work_area", "OWA"),
    ("private_office", "PVO"),
    ("meeting", "MTG"),
    ("phone_booth", "PHB"),
    ("focus_room", "FOC"),
    ("kitchen", "KIT"),
    ("lounge", "LNG"),
    ("dining", "DIN"),
    ("reception", "REC"),
    ("storage", "STO"),
    ("bathroom_men", "BRM"),
    ("bathroom_women", "BRW"),
    ("bathroom", "BTH"),
    ("bedroom", "BDR"),
    ("living_room", "LIV"),
    ("master_bedroom", "MBR"),
    ("guest_room", "GUE"),
    ("laundry", "LAU"),
    ("home_office", "HOF"),
]

# Display names derived from type names
_DISPLAY_NAMES: dict[str, str] = {
    t: t.replace("_", " ").title() for t, _ in DEFAULT_SPACE_TYPES
}
_DISPLAY_NAMES["circulation"] = "Circulation"


def _get_display_name(type_name: str) -> str:
    return _DISPLAY_NAMES.get(type_name, type_name.replace("_", " ").title())


# ---------------------------------------------------------------------------
# Space sampling (typed stages)
# ---------------------------------------------------------------------------

def _get_space_pool(cfg: DataConfig) -> list[tuple[str, str]]:
    """Get space type pool from config or default."""
    if cfg.space_types:
        return [(s.type, s.code) for s in cfg.space_types]
    return DEFAULT_SPACE_TYPES


def sample_spaces(
    num_rooms: int,
    rng: random.Random,
    cfg: DataConfig,
) -> list[tuple[str, str, str, str]]:
    """Sample space types and assign instance IDs.

    Always includes one circulation space as the hub.

    Returns:
        List of (instance_id, short_code_id, type_name, display_name).
    """
    pool = _get_space_pool(cfg)
    circ_type = cfg.corridor.type
    circ_code = "COR"

    type_counts: dict[str, int] = {circ_type: 1}
    spaces = [(f"{circ_type}_1", f"{circ_code}_1", circ_type,
               _get_display_name(circ_type))]

    room_types = rng.choices(pool, k=num_rooms)
    for type_name, short_code in room_types:
        type_counts[type_name] = type_counts.get(type_name, 0) + 1
        n = type_counts[type_name]
        spaces.append((
            f"{type_name}_{n}", f"{short_code}_{n}",
            type_name, _get_display_name(type_name),
        ))

    return spaces


# ---------------------------------------------------------------------------
# Connectivity generation (typed stages)
# ---------------------------------------------------------------------------

def _generate_connectivity(
    spaces: list[tuple[str, str, str, str]],
    regions: list[Region],
    assignment: dict[int, str],
    rng: random.Random,
) -> list[tuple[str, str, str]]:
    """Generate connectivity rules based on actual adjacency.

    Returns list of (source_short, target_short, relation).
    """
    id_to_short = {s[0]: s[1] for s in spaces}
    circ_id = next((s[0] for s in spaces if s[2] == "circulation"), None)
    circ_short = id_to_short[circ_id] if circ_id else None
    adj_graph = build_adjacency_graph(regions)

    rules: list[tuple[str, str, str]] = []

    if circ_id:
        circ_idx = next(k for k, v in assignment.items() if v == circ_id)
        for idx, sid in assignment.items():
            if sid == circ_id:
                continue
            if idx in adj_graph[circ_idx]:
                rules.append((id_to_short[sid], circ_short, "door_to"))

    for idx_a in range(len(regions)):
        for idx_b in adj_graph[idx_a]:
            if idx_b <= idx_a:
                continue
            sid_a, sid_b = assignment[idx_a], assignment[idx_b]
            if sid_a == circ_id or sid_b == circ_id:
                continue
            if rng.random() < 0.3:
                rules.append((
                    id_to_short[sid_a], id_to_short[sid_b], "adjacent_to"))

    return rules


# ---------------------------------------------------------------------------
# Door derivation (typed stages)
# ---------------------------------------------------------------------------

def _derive_doors(
    regions: list[Region],
    assignment: dict[int, str],
    id_to_short: dict[str, str],
    rules: list[tuple[str, str, str]],
    rng: random.Random,
) -> list[dict]:
    """Derive door placements ensuring global connectivity."""
    short_to_id = {v: k for k, v in id_to_short.items()}
    id_to_idx = {v: k for k, v in assignment.items()}
    adj_graph = build_adjacency_graph(regions)

    doors: list[dict] = []
    connected_pairs: set[frozenset[str]] = set()

    for src_short, tgt_short, relation in rules:
        if relation != "door_to":
            continue
        src_id = short_to_id.get(src_short)
        tgt_id = short_to_id.get(tgt_short)
        if not src_id or not tgt_id:
            continue
        src_idx, tgt_idx = id_to_idx.get(src_id), id_to_idx.get(tgt_id)
        if src_idx is None or tgt_idx is None:
            continue
        boundary = regions[src_idx].shared_boundary_cells(regions[tgt_idx])
        if boundary:
            src_cell, tgt_cell = rng.choice(boundary)
            doors.append({
                "src_code": src_short, "tgt_code": tgt_short,
                "src_cell": src_cell, "tgt_cell": tgt_cell,
            })
            connected_pairs.add(frozenset([src_id, tgt_id]))

    # BFS spanning tree for global connectivity
    all_ids = set(assignment.values())
    visited: set[str] = set()
    start = next((s for s in all_ids if "circulation" in s), next(iter(all_ids)))
    visited.add(start)
    queue = [start]

    while queue:
        current = queue.pop(0)
        current_idx = id_to_idx[current]
        for neighbor_idx in adj_graph[current_idx]:
            neighbor = assignment[neighbor_idx]
            if neighbor in visited:
                continue
            pair = frozenset([current, neighbor])
            if pair not in connected_pairs:
                boundary = regions[current_idx].shared_boundary_cells(
                    regions[neighbor_idx])
                if boundary:
                    src_cell, tgt_cell = rng.choice(boundary)
                    doors.append({
                        "src_code": id_to_short[current],
                        "tgt_code": id_to_short[neighbor],
                        "src_cell": src_cell, "tgt_cell": tgt_cell,
                    })
                    connected_pairs.add(pair)
            visited.add(neighbor)
            queue.append(neighbor)

    return doors


# ---------------------------------------------------------------------------
# Space assignment (typed stages)
# ---------------------------------------------------------------------------

def _assign_spaces(
    spaces: list[tuple[str, str, str, str]],
    regions: list[Region],
    corridor_idx: int,
    rng: random.Random,
) -> dict[int, str] | None:
    """Assign spaces to regions: circulation → corridor, rest randomly."""
    circ_id = spaces[0][0]
    room_ids = [s[0] for s in spaces[1:]]
    rng.shuffle(room_ids)

    assignment: dict[int, str] = {}
    room_i = 0
    for i in range(len(regions)):
        if i == corridor_idx:
            assignment[i] = circ_id
        else:
            if room_i < len(room_ids):
                assignment[i] = room_ids[room_i]
                room_i += 1

    return assignment if len(assignment) == len(spaces) else None


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

def _build_prompt_generic(rows: int, cols: int, num_spaces: int) -> str:
    """Build Stage A prompt with SPC_N codes."""
    total = rows * cols
    space_ids = [f"SPC_{i}" for i in range(1, num_spaces + 1)]
    space_rows = "\n".join(f"| {sid} | contiguous |" for sid in space_ids)

    return (
        f"## Grid\n"
        f"- Size: {rows} rows × {cols} columns\n"
        f"- Total cells: {total}\n"
        f"- You must allocate ALL {total} cells — no cell may be left empty.\n"
        f"\n"
        f"## Required Spaces\n"
        f"| Space ID | Constraints |\n"
        f"|----------|-------------|\n"
        f"{space_rows}\n"
        f"\n"
        f"## Output Format\n"
        f"Respond with a LAYOUT section.\n"
        f"One cell per entry as `(row;col)space_id`, row-major order:\n"
        f"```\n"
        f"LAYOUT:\n"
        f"(0;0){space_ids[0]} (0;1){space_ids[0]} (0;2){space_ids[1]} ...\n"
        f"(1;0){space_ids[0]} (1;1){space_ids[0]} (1;2){space_ids[1]} ...\n"
        f"```"
    )


def _build_prompt_typed(
    rows: int,
    cols: int,
    spaces: list[tuple[str, str, str, str]],
    rules: list[tuple[str, str, str]],
    stage: StageConfig,
) -> str:
    """Build Stage B prompt with real types, connectivity, and output format."""
    total = rows * cols

    space_rows = "\n".join(
        f"| {short} | {display} | {stype} | contiguous |"
        for _, short, stype, display in spaces
    )

    parts = [
        f"## Grid\n"
        f"- Size: {rows} rows × {cols} columns\n"
        f"- Total cells: {total}\n"
        f"- You must allocate ALL {total} cells — no cell may be left empty.",

        f"## Required Spaces\n"
        f"| ID | Name | Type | Constraints |\n"
        f"|----|------|------|-------------|\n"
        f"{space_rows}",
    ]

    if stage.include_connectivity and rules:
        conn_lines = []
        for src, tgt, relation in rules:
            if relation == "door_to":
                conn_lines.append(f"- {src} ←→ {tgt} (door connection)")
            elif relation == "adjacent_to":
                conn_lines.append(f"- {src} ─┄─ {tgt} (must be adjacent)")
        parts.append("## Connectivity Requirements\n" + "\n".join(conn_lines))

    parts.append(
        "## General Constraints\n"
        "- Every cell must be allocated to exactly one space.\n"
        "- All spaces must be contiguous (connected cells).\n"
        "- Doors connect two adjacent cells belonging to different spaces.\n"
        "- All spaces must be reachable from each other via doors."
    )

    if stage.include_windows:
        parts.append(
            f"## Window Placement\n"
            f"Place windows on perimeter cell edges using architectural judgement.\n"
            f"- Windows may ONLY be on cells at the grid boundary.\n"
            f"- Top edge: row 0. Bottom edge: row {rows - 1}.\n"
            f"- Left edge: column 0. Right edge: column {cols - 1}.\n"
            f"- Valid edges: top, right, bottom, left."
        )

    # Output format section
    c1 = spaces[0][1] if len(spaces) > 0 else "COR_1"
    c2 = spaces[1][1] if len(spaces) > 1 else "BDR_1"

    sections = ["LAYOUT, DOORS"]
    if stage.include_windows:
        sections = ["LAYOUT, DOORS, and WINDOWS"]

    fmt = (
        f"## Output Format\n"
        f"Respond with {sections[0]} sections.\n\n"
        f"### LAYOUT\n"
        f"One cell per entry as `(row;col)space_id`, row-major order:\n"
        f"```\n"
        f"LAYOUT:\n"
        f"(0;0){c1} (0;1){c1} (0;2){c2} ...\n"
        f"(1;0){c1} (1;1){c1} (1;2){c2} ...\n"
        f"```\n\n"
        f"### DOORS\n"
        f"One door per line — a pair of adjacent cells with their space IDs:\n"
        f"```\n"
        f"DOORS:\n"
        f"(1;1){c2} - (1;2){c1}\n"
        f"```"
    )

    if stage.include_windows:
        fmt += (
            f"\n\n### WINDOWS\n"
            f"One window per line as `(row;col)edge`:\n"
            f"```\n"
            f"WINDOWS:\n"
            f"(0;0)top\n"
            f"(0;1)top\n"
            f"```"
        )

    parts.append(fmt)
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Completion renderers
# ---------------------------------------------------------------------------

def _render_layout(
    regions: list[Region],
    assignment: dict[int, str],
    rows: int,
    cols: int,
) -> str:
    """Render LAYOUT-only completion (Stage A)."""
    cell_to_code: dict[tuple[int, int], str] = {}
    for idx, code in assignment.items():
        for r, c in regions[idx].cells:
            cell_to_code[(r, c)] = code

    lines = []
    for r in range(rows):
        row_cells = [f"({r};{c}){cell_to_code.get((r, c), '???')}"
                     for c in range(cols)]
        lines.append(" ".join(row_cells))

    return "LAYOUT:\n" + "\n".join(lines)


def _render_completion(
    regions: list[Region],
    assignment: dict[int, str],
    id_to_short: dict[str, str],
    doors: list[dict],
    windows: list[dict],
    rows: int,
    cols: int,
    stage: StageConfig,
) -> str:
    """Render LAYOUT + optional DOORS + optional WINDOWS."""
    cell_to_code: dict[tuple[int, int], str] = {}
    for idx, instance_id in assignment.items():
        code = id_to_short[instance_id]
        for r, c in regions[idx].cells:
            cell_to_code[(r, c)] = code

    # LAYOUT
    layout_lines = []
    for r in range(rows):
        row_cells = [f"({r};{c}){cell_to_code.get((r, c), '???')}"
                     for c in range(cols)]
        layout_lines.append(" ".join(row_cells))

    parts = ["LAYOUT:\n" + "\n".join(layout_lines)]

    # DOORS
    if stage.include_doors:
        door_lines = []
        for door in doors:
            sr, sc = door["src_cell"].split(";")
            tr, tc = door["tgt_cell"].split(";")
            door_lines.append(
                f"({sr};{sc}){door['src_code']} - "
                f"({tr};{tc}){door['tgt_code']}")
        parts.append("DOORS:\n" + "\n".join(door_lines) if door_lines
                      else "DOORS:")

    # WINDOWS
    if stage.include_windows:
        window_lines = []
        for w in windows:
            r, c = w["cell_id"].split(";")
            window_lines.append(f"({r};{c}){w['edge']}")
        parts.append("WINDOWS:\n" + "\n".join(window_lines) if window_lines
                      else "WINDOWS:")

    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Example generation
# ---------------------------------------------------------------------------

def generate_one(cfg: DataConfig, rng: random.Random) -> dict | None:
    """Generate one training example based on stage config."""
    rows = rng.randint(*cfg.grid.rows)
    cols = rng.randint(*cfg.grid.cols)

    if cfg.stage.use_generic_codes:
        return _generate_generic(cfg, rows, cols, rng)
    else:
        return _generate_typed(cfg, rows, cols, rng)


def _generate_generic(
    cfg: DataConfig, rows: int, cols: int, rng: random.Random,
) -> dict | None:
    """Stage A: generic SPC_N codes, LAYOUT only."""
    r_min, r_max = cfg.grid.num_spaces or (3, 10)
    num_spaces = rng.randint(r_min, min(r_max, (rows * cols) // 4))

    regions = bsp_partition(rows, cols, num_spaces,
                            min_width=2, min_height=2, rng=rng)
    if len(regions) != num_spaces:
        return None

    assignment = {i: f"SPC_{i + 1}" for i in range(num_spaces)}
    prompt = _build_prompt_generic(rows, cols, num_spaces)
    completion = _render_layout(regions, assignment, rows, cols)

    return {
        "prompt": prompt, "completion": completion,
        "rows": rows, "cols": cols, "num_spaces": num_spaces,
    }


def _generate_typed(
    cfg: DataConfig, rows: int, cols: int, rng: random.Random,
) -> dict | None:
    """Stage B: real types, doors, windows, connectivity."""
    r_min, r_max = cfg.grid.num_rooms or (3, 9)
    num_rooms = rng.randint(r_min, min(r_max, (rows * cols) // 8))

    spaces = sample_spaces(num_rooms, rng, cfg)
    num_spaces = len(spaces)

    all_regions, corridor_idx = corridor_partition(
        rows, cols, num_rooms, rng=rng, corridor_width=cfg.corridor.width)
    if len(all_regions) != num_spaces:
        return None

    assignment = _assign_spaces(spaces, all_regions, corridor_idx, rng)
    if assignment is None or len(assignment) != num_spaces:
        return None

    id_to_short = {s[0]: s[1] for s in spaces}

    rules = (_generate_connectivity(spaces, all_regions, assignment, rng)
             if cfg.stage.include_connectivity else [])
    doors = (_derive_doors(all_regions, assignment, id_to_short, rules, rng)
             if cfg.stage.include_doors else [])
    windows = (derive_windows(all_regions, assignment, rows, cols, rng=rng,
                              min_windows=cfg.windows.min_count,
                              max_windows=cfg.windows.max_count)
               if cfg.stage.include_windows else [])

    prompt = _build_prompt_typed(rows, cols, spaces, rules, cfg.stage)
    completion = _render_completion(
        all_regions, assignment, id_to_short, doors, windows,
        rows, cols, cfg.stage)

    return {
        "prompt": prompt, "completion": completion,
        "rows": rows, "cols": cols, "num_spaces": num_spaces,
        "spaces": [(s[0], s[1]) for s in spaces], "rules": rules,
    }


# ---------------------------------------------------------------------------
# Batch generation + export
# ---------------------------------------------------------------------------

def generate_dataset(cfg: DataConfig, seed: int = 42) -> list[dict]:
    """Generate a batch of training examples."""
    rng = random.Random(seed)
    results: list[dict] = []
    attempts = 0

    while len(results) < cfg.count:
        attempts += 1
        if attempts > cfg.count * cfg.max_attempts_per_sample:
            print(f"Warning: {attempts} attempts, only "
                  f"{len(results)}/{cfg.count} examples generated.")
            break

        example = generate_one(cfg, rng)
        if example is not None:
            results.append(example)

    return results


def save_dataset(
    examples: list[dict],
    output: str | Path,
    fmt: str = "chat",
) -> None:
    """Save examples as JSONL."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    with open(output, "w") as f:
        for ex in examples:
            if fmt == "chat":
                entry = {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": ex["prompt"]},
                        {"role": "assistant", "content": ex["completion"]},
                    ]
                }
            else:
                entry = {"prompt": ex["prompt"], "completion": ex["completion"]}
            f.write(json.dumps(entry) + "\n")


# ---------------------------------------------------------------------------
# Prompt generation for inference/RLVR
# ---------------------------------------------------------------------------

def build_prompt(cfg: DataConfig, rng: random.Random) -> tuple[str, dict]:
    """Build a single prompt from config (for inference/RLVR).

    Returns (prompt_text, metadata_dict).
    """
    rows = rng.randint(*cfg.grid.rows)
    cols = rng.randint(*cfg.grid.cols)

    if cfg.stage.use_generic_codes:
        r_min, r_max = cfg.grid.num_spaces or (3, 10)
        num_spaces = rng.randint(r_min, min(r_max, (rows * cols) // 4))
        prompt = _build_prompt_generic(rows, cols, num_spaces)
        return prompt, {"rows": rows, "cols": cols, "num_spaces": num_spaces}
    else:
        r_min, r_max = cfg.grid.num_rooms or (3, 9)
        num_rooms = rng.randint(r_min, min(r_max, (rows * cols) // 8))
        spaces = sample_spaces(num_rooms, rng, cfg)
        circ_short = spaces[0][1]
        rules = [(s[1], circ_short, "door_to") for s in spaces[1:]]
        prompt = _build_prompt_typed(rows, cols, spaces, rules, cfg.stage)
        return prompt, {"rows": rows, "cols": cols, "num_spaces": len(spaces)}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate synthetic training data from experiment config")
    parser.add_argument("config", help="Path to experiment YAML")
    parser.add_argument("--seed", type=int, default=None,
                        help="Override experiment seed")
    parser.add_argument("--preview", type=int, default=0,
                        help="Print N examples to stdout")
    args = parser.parse_args()

    exp = load_experiment_config(args.config)
    seed = args.seed if args.seed is not None else exp.experiment.seed

    print(f"Generating {exp.data.count} examples "
          f"(stage: generic={exp.data.stage.use_generic_codes}, "
          f"doors={exp.data.stage.include_doors}, "
          f"windows={exp.data.stage.include_windows})...")

    examples = generate_dataset(exp.data, seed=seed)
    print(f"Generated {len(examples)} examples.")

    if args.preview > 0:
        for i, ex in enumerate(examples[:args.preview]):
            print(f"\n{'=' * 60}\n=== Example {i + 1} ===\n{'=' * 60}")
            print(ex["prompt"])
            print(f"\n--- Completion ---\n")
            print(ex["completion"][:500])
            if len(ex["completion"]) > 500:
                print(f"... ({len(ex['completion'])} chars total)")

    save_dataset(examples, exp.data.output, fmt=exp.data.format)
    print(f"Saved to {exp.data.output}")
