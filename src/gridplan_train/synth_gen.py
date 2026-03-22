"""Synthetic floor plan generator using BSP partitioning.

Generates valid floor plan examples for SFT training by:
1. Reading a gridplan-eval config YAML
2. Partitioning the grid via recursive BSP (Binary Space Partitioning)
3. Assigning space IDs to regions with constraint-aware placement
4. Deriving doors from region boundaries
5. Deriving windows from perimeter cells
6. Validating via the evaluator (reject failures)
7. Outputting as text grid format + JSONL
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from gridplan_eval.config.schema import (
    EvalConfig,
    ConnectionType,
    ConnectivityRule,
    extract_type_from_instance_id,
)
from gridplan_eval.config.loader import load_config
from gridplan_eval.evaluator import Evaluator
from gridplan_eval.run_eval import extract_topology

from gridplan_train.text_parser import render_text_grid


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Region:
    """A rectangular region in the grid."""

    row_start: int
    row_end: int  # exclusive
    col_start: int
    col_end: int  # exclusive

    @property
    def height(self) -> int:
        return self.row_end - self.row_start

    @property
    def width(self) -> int:
        return self.col_end - self.col_start

    @property
    def area(self) -> int:
        return self.height * self.width

    @property
    def cells(self) -> list[tuple[int, int]]:
        return [
            (r, c)
            for r in range(self.row_start, self.row_end)
            for c in range(self.col_start, self.col_end)
        ]

    def cell_ids(self) -> list[str]:
        return [f"{r};{c}" for r, c in self.cells]

    def is_adjacent_to(self, other: Region) -> bool:
        """Check if two regions share a boundary edge (4-connected)."""
        # Horizontal adjacency: same row range, columns touch
        if self.row_start < other.row_end and other.row_start < self.row_end:
            if self.col_end == other.col_start or other.col_end == self.col_start:
                return True
        # Vertical adjacency: same column range, rows touch
        if self.col_start < other.col_end and other.col_start < self.col_end:
            if self.row_end == other.row_start or other.row_end == self.row_start:
                return True
        return False

    def shared_boundary_cells(self, other: Region) -> list[tuple[str, str]]:
        """Get pairs of adjacent cells on the shared boundary.

        Returns list of (cell_in_self, cell_in_other) pairs.
        """
        pairs = []
        for r, c in self.cells:
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if (
                    other.row_start <= nr < other.row_end
                    and other.col_start <= nc < other.col_end
                ):
                    pairs.append((f"{r};{c}", f"{nr};{nc}"))
        return pairs

    def touches_perimeter(self, grid_rows: int, grid_cols: int) -> bool:
        """Check if region has cells on the grid perimeter."""
        return (
            self.row_start == 0
            or self.row_end == grid_rows
            or self.col_start == 0
            or self.col_end == grid_cols
        )

    def perimeter_edges(self, grid_rows: int, grid_cols: int) -> list[tuple[str, str]]:
        """Get (cell_id, edge) for cells on the grid perimeter."""
        edges = []
        for r, c in self.cells:
            if r == 0:
                edges.append((f"{r};{c}", "top"))
            if r == grid_rows - 1:
                edges.append((f"{r};{c}", "bottom"))
            if c == 0:
                edges.append((f"{r};{c}", "left"))
            if c == grid_cols - 1:
                edges.append((f"{r};{c}", "right"))
        return edges


# ---------------------------------------------------------------------------
# BSP partitioning
# ---------------------------------------------------------------------------

def bsp_partition(
    rows: int,
    cols: int,
    num_regions: int,
    min_width: int = 2,
    min_height: int = 2,
    rng: random.Random | None = None,
) -> list[Region]:
    """Partition a grid into rectangular regions using BSP.

    Args:
        rows: Grid height.
        cols: Grid width.
        num_regions: Target number of regions.
        min_width: Minimum region width.
        min_height: Minimum region height.
        rng: Random number generator.

    Returns:
        List of non-overlapping, full-coverage rectangular regions.
    """
    if rng is None:
        rng = random.Random()

    root = Region(0, rows, 0, cols)
    regions = [root]

    # Repeatedly split the largest region until we have enough
    max_attempts = num_regions * 10
    attempts = 0

    while len(regions) < num_regions and attempts < max_attempts:
        attempts += 1

        # Pick a region to split — prefer larger regions
        splittable = [
            r for r in regions
            if (r.height >= min_height * 2 or r.width >= min_width * 2)
        ]
        if not splittable:
            break

        # Weight by area so larger regions are more likely to be split
        weights = [r.area for r in splittable]
        region = rng.choices(splittable, weights=weights, k=1)[0]
        regions.remove(region)

        # Decide split direction
        can_split_h = region.height >= min_height * 2
        can_split_v = region.width >= min_width * 2

        if can_split_h and can_split_v:
            # Prefer splitting the longer dimension
            if region.height > region.width:
                split_h = rng.random() < 0.7
            elif region.width > region.height:
                split_h = rng.random() < 0.3
            else:
                split_h = rng.random() < 0.5
        elif can_split_h:
            split_h = True
        elif can_split_v:
            split_h = False
        else:
            regions.append(region)
            continue

        if split_h:
            # Horizontal split (split rows)
            min_split = region.row_start + min_height
            max_split = region.row_end - min_height
            if min_split > max_split:
                regions.append(region)
                continue
            split_at = rng.randint(min_split, max_split)
            r1 = Region(region.row_start, split_at, region.col_start, region.col_end)
            r2 = Region(split_at, region.row_end, region.col_start, region.col_end)
        else:
            # Vertical split (split columns)
            min_split = region.col_start + min_width
            max_split = region.col_end - min_width
            if min_split > max_split:
                regions.append(region)
                continue
            split_at = rng.randint(min_split, max_split)
            r1 = Region(region.row_start, region.row_end, region.col_start, split_at)
            r2 = Region(region.row_start, region.row_end, split_at, region.col_end)

        regions.append(r1)
        regions.append(r2)

    return regions


def corridor_partition(
    rows: int,
    cols: int,
    num_rooms: int,
    rng: random.Random | None = None,
    corridor_width: int = 2,
) -> tuple[list[Region], int]:
    """Partition a grid with a central corridor and rooms on both sides.

    Creates a layout where:
    - A corridor runs horizontally or vertically through the grid
    - Rooms are placed on both sides of the corridor via BSP
    - The corridor region is adjacent to all room regions

    This solves the structural problem where most rooms need a door to
    a circulation/corridor space.

    Args:
        rows: Grid height.
        cols: Grid width.
        num_rooms: Number of non-corridor rooms to create.
        rng: Random number generator.
        corridor_width: Width of the corridor in cells.

    Returns:
        Tuple of (regions, corridor_index) where corridor_index is the
        index of the corridor region in the list.
    """
    if rng is None:
        rng = random.Random()

    # Decide corridor orientation
    horizontal = rng.random() < 0.5

    if horizontal:
        # Horizontal corridor: splits grid into top and bottom halves
        corridor_row = rng.randint(
            max(2, rows // 3),
            min(rows - 3, 2 * rows // 3),
        )
        corridor = Region(corridor_row, corridor_row + corridor_width, 0, cols)
        top_area = Region(0, corridor_row, 0, cols)
        bottom_area = Region(corridor_row + corridor_width, rows, 0, cols)
    else:
        # Vertical corridor: splits grid into left and right halves
        corridor_col = rng.randint(
            max(2, cols // 3),
            min(cols - 3, 2 * cols // 3),
        )
        corridor = Region(0, rows, corridor_col, corridor_col + corridor_width)
        top_area = Region(0, rows, 0, corridor_col)
        bottom_area = Region(0, rows, corridor_col + corridor_width, cols)

    # Distribute rooms between the two sides
    rooms_side_a = num_rooms // 2
    rooms_side_b = num_rooms - rooms_side_a

    # BSP each side
    side_a_regions = bsp_partition(
        top_area.height, top_area.width, rooms_side_a,
        min_width=2, min_height=2, rng=rng,
    )
    # Offset to actual grid coordinates
    side_a_regions = [
        Region(
            r.row_start + top_area.row_start,
            r.row_end + top_area.row_start,
            r.col_start + top_area.col_start,
            r.col_end + top_area.col_start,
        )
        for r in side_a_regions
    ]

    side_b_regions = bsp_partition(
        bottom_area.height, bottom_area.width, rooms_side_b,
        min_width=2, min_height=2, rng=rng,
    )
    side_b_regions = [
        Region(
            r.row_start + bottom_area.row_start,
            r.row_end + bottom_area.row_start,
            r.col_start + bottom_area.col_start,
            r.col_end + bottom_area.col_start,
        )
        for r in side_b_regions
    ]

    # Combine: corridor + all rooms
    all_regions = side_a_regions + side_b_regions + [corridor]
    corridor_index = len(all_regions) - 1

    return all_regions, corridor_index


# ---------------------------------------------------------------------------
# Constraint-aware space assignment
# ---------------------------------------------------------------------------

def build_adjacency_graph(regions: list[Region]) -> dict[int, set[int]]:
    """Build adjacency graph between regions (by index)."""
    adj: dict[int, set[int]] = {i: set() for i in range(len(regions))}
    for i in range(len(regions)):
        for j in range(i + 1, len(regions)):
            if regions[i].is_adjacent_to(regions[j]):
                adj[i].add(j)
                adj[j].add(i)
    return adj


def assign_spaces_to_regions(
    regions: list[Region],
    config: EvalConfig,
    rng: random.Random | None = None,
    max_attempts: int = 5000,
    forced_assignments: dict[int, str] | None = None,
) -> dict[int, str] | None:
    """Assign space instance IDs to regions satisfying connectivity constraints.

    Uses random shuffling with constraint checking.

    Args:
        regions: List of regions from BSP.
        config: Evaluation config with spaces and connectivity.
        rng: Random number generator.
        max_attempts: Maximum attempts.
        forced_assignments: Optional dict of {region_idx: instance_id} to pre-assign.

    Returns:
        Dict mapping region index to instance_id, or None if no valid assignment found.
    """
    if rng is None:
        rng = random.Random()

    instance_ids = list(config.spaces.keys())
    if len(instance_ids) != len(regions):
        return None

    forced_assignments = forced_assignments or {}

    adj_graph = build_adjacency_graph(regions)
    rules = config.get_connectivity_rules()

    # Parse constraints into fast-lookup structures
    door_pairs: set[frozenset[str]] = set()
    adjacent_pairs: set[frozenset[str]] = set()
    avoid_pairs: set[frozenset[str]] = set()

    for rule in rules:
        pair = frozenset([rule.source, rule.target])
        if rule.relation == ConnectionType.DOOR_TO:
            door_pairs.add(pair)
        elif rule.relation == ConnectionType.ADJACENT_TO:
            adjacent_pairs.add(pair)
        elif rule.relation == ConnectionType.AVOID:
            avoid_pairs.add(pair)

    # Spaces that need facade access
    facade_required = {
        iid for iid, cfg in config.spaces.items()
        if cfg.facade_access == "required"
    }

    grid_rows = config.grid.height
    grid_cols = config.grid.width

    best_assignment: dict[int, str] | None = None
    best_score = -1

    # Compute free indices and IDs (not forced)
    forced_ids = set(forced_assignments.values())
    free_ids = [sid for sid in instance_ids if sid not in forced_ids]
    free_indices = [i for i in range(len(regions)) if i not in forced_assignments]

    for _ in range(max_attempts):
        # Shuffle free IDs and build assignment
        shuffled_free = free_ids.copy()
        rng.shuffle(shuffled_free)

        assignment = dict(forced_assignments)
        for idx, sid in zip(free_indices, shuffled_free):
            assignment[idx] = sid

        # Check hard constraints
        valid = True
        score = 0

        # 1. Facade access
        for idx, sid in assignment.items():
            if sid in facade_required:
                if not regions[idx].touches_perimeter(grid_rows, grid_cols):
                    valid = False
                    break

        if not valid:
            continue

        # 2. Avoidance constraints
        for pair in avoid_pairs:
            ids = list(pair)
            idx_a = next((k for k, v in assignment.items() if v == ids[0]), None)
            idx_b = next((k for k, v in assignment.items() if v == ids[1]), None)
            if idx_a is not None and idx_b is not None:
                if idx_b in adj_graph[idx_a]:
                    valid = False
                    break

        if not valid:
            continue

        # 3. Door pairs MUST be adjacent (hard constraint)
        for pair in door_pairs:
            ids = list(pair)
            idx_a = next((k for k, v in assignment.items() if v == ids[0]), None)
            idx_b = next((k for k, v in assignment.items() if v == ids[1]), None)
            if idx_a is not None and idx_b is not None:
                if idx_b not in adj_graph[idx_a]:
                    valid = False
                    break

        if not valid:
            continue

        # 4. Score adjacency satisfaction (soft constraint)
        for pair in adjacent_pairs:
            ids = list(pair)
            idx_a = next((k for k, v in assignment.items() if v == ids[0]), None)
            idx_b = next((k for k, v in assignment.items() if v == ids[1]), None)
            if idx_a is not None and idx_b is not None:
                if idx_b in adj_graph[idx_a]:
                    score += 1

        # 5. Area constraints (soft)
        for idx, sid in assignment.items():
            cfg = config.spaces[sid]
            area = regions[idx].area
            if cfg.min_area is not None and area < cfg.min_area:
                score -= 2
            if cfg.max_area is not None and area > cfg.max_area:
                score -= 2

        if score > best_score:
            best_score = score
            best_assignment = assignment.copy()

        # Perfect score: all adjacency constraints also satisfied
        if score >= len(adjacent_pairs):
            return assignment

    return best_assignment


# ---------------------------------------------------------------------------
# Door and window derivation
# ---------------------------------------------------------------------------

def derive_doors(
    regions: list[Region],
    assignment: dict[int, str],
    config: EvalConfig,
    rng: random.Random | None = None,
) -> list[dict]:
    """Derive door connections from region boundaries.

    Places doors between all pairs that need door_to connectivity,
    plus doors between all other adjacent spaces for global connectivity.

    Args:
        regions: List of regions.
        assignment: Region index → space instance_id.
        config: Eval config with connectivity rules.
        rng: Random number generator.

    Returns:
        List of door dicts for the evaluator format.
    """
    if rng is None:
        rng = random.Random()

    rules = config.get_connectivity_rules()
    door_pairs: set[frozenset[str]] = set()
    for rule in rules:
        if rule.relation == ConnectionType.DOOR_TO:
            door_pairs.add(frozenset([rule.source, rule.target]))

    # Reverse lookup: space_id → region index
    space_to_idx = {sid: idx for idx, sid in assignment.items()}

    doors = []
    placed_pairs: set[frozenset[str]] = set()

    # First: required door connections
    for pair in door_pairs:
        ids = list(pair)
        idx_a = space_to_idx.get(ids[0])
        idx_b = space_to_idx.get(ids[1])
        if idx_a is None or idx_b is None:
            continue

        boundary = regions[idx_a].shared_boundary_cells(regions[idx_b])
        if boundary:
            src_cell, tgt_cell = rng.choice(boundary)
            doors.append({
                "source_space_id": ids[0],
                "target_space_id": ids[1],
                "source_cell_id": src_cell,
                "target_cell_id": tgt_cell,
            })
            placed_pairs.add(pair)

    # Second: ensure global connectivity by adding doors between adjacent
    # regions that don't have one yet (greedy spanning tree approach)
    adj_graph = build_adjacency_graph(regions)
    connected: set[str] = set()

    if assignment:
        # Start from circulation if present, else first space
        circ = next((sid for sid in assignment.values() if "circulation" in sid), None)
        start = circ or next(iter(assignment.values()))
        connected.add(start)

    # BFS to connect everything
    queue = [start]
    while queue:
        current = queue.pop(0)
        current_idx = space_to_idx[current]

        for neighbor_idx in adj_graph[current_idx]:
            neighbor = assignment[neighbor_idx]
            if neighbor in connected:
                continue

            pair = frozenset([current, neighbor])
            if pair not in placed_pairs:
                boundary = regions[current_idx].shared_boundary_cells(regions[neighbor_idx])
                if boundary:
                    src_cell, tgt_cell = rng.choice(boundary)
                    doors.append({
                        "source_space_id": current,
                        "target_space_id": neighbor,
                        "source_cell_id": src_cell,
                        "target_cell_id": tgt_cell,
                    })
                    placed_pairs.add(pair)

            connected.add(neighbor)
            queue.append(neighbor)

    return doors


def derive_windows(
    regions: list[Region],
    assignment: dict[int, str],
    grid_rows: int,
    grid_cols: int,
    rng: random.Random | None = None,
    min_windows: int = 3,
    max_windows: int = 15,
) -> list[dict]:
    """Derive window placements from perimeter edges.

    Places windows on perimeter cells of spaces, with some randomness.

    Args:
        regions: List of regions.
        assignment: Region index → space instance_id.
        grid_rows: Grid height.
        grid_cols: Grid width.
        rng: Random number generator.
        min_windows: Minimum total windows.
        max_windows: Maximum total windows.

    Returns:
        List of window dicts {cell_id, edge}.
    """
    if rng is None:
        rng = random.Random()

    # Collect all perimeter edges
    all_edges: list[tuple[str, str]] = []
    for idx, sid in assignment.items():
        edges = regions[idx].perimeter_edges(grid_rows, grid_cols)
        all_edges.extend(edges)

    if not all_edges:
        return []

    # Select a random subset
    num_windows = rng.randint(min(min_windows, len(all_edges)), min(max_windows, len(all_edges)))
    selected = rng.sample(all_edges, num_windows)

    return [{"cell_id": cell_id, "edge": edge} for cell_id, edge in selected]


# ---------------------------------------------------------------------------
# Main generator
# ---------------------------------------------------------------------------

def generate_one(
    config: EvalConfig | str,
    rng: random.Random | None = None,
    validate: bool = True,
) -> dict | None:
    """Generate one synthetic floor plan.

    Args:
        config: EvalConfig or path to YAML.
        rng: Random number generator.
        validate: If True, validate with evaluator and return None on failure.

    Returns:
        Dict with keys: allocation, doors, windows, text, config_path.
        Or None if generation/validation fails.
    """
    if isinstance(config, str):
        config_path = config
        config = load_config(config)
    else:
        config_path = "<inline>"

    if rng is None:
        rng = random.Random()

    num_spaces = len(config.spaces)
    grid_rows = config.grid.height
    grid_cols = config.grid.width

    # Detect hub space: the space that has the most door_to connections
    rules = config.get_connectivity_rules()
    door_counts: dict[str, int] = {}
    for rule in rules:
        if rule.relation == ConnectionType.DOOR_TO:
            door_counts[rule.source] = door_counts.get(rule.source, 0) + 1
            door_counts[rule.target] = door_counts.get(rule.target, 0) + 1

    hub_space = max(door_counts, key=door_counts.get) if door_counts else None
    hub_doors = door_counts.get(hub_space, 0) if hub_space else 0

    # Use corridor partition if there's a hub space connected to many rooms
    if hub_space and hub_doors >= num_spaces // 2:
        num_rooms = num_spaces - 1  # exclude the hub
        regions, corridor_idx = corridor_partition(
            grid_rows, grid_cols, num_rooms,
            rng=rng, corridor_width=2,
        )
        if len(regions) != num_spaces:
            return None

        # Pre-assign hub to the corridor region
        instance_ids = list(config.spaces.keys())
        other_ids = [sid for sid in instance_ids if sid != hub_space]

        # Try constraint-aware assignment for the remaining spaces
        assignment = assign_spaces_to_regions(
            regions, config, rng=rng,
            forced_assignments={corridor_idx: hub_space},
        )
    else:
        # Standard BSP for configs without a clear hub
        regions = bsp_partition(
            grid_rows, grid_cols, num_spaces,
            min_width=2, min_height=2, rng=rng,
        )
        if len(regions) != num_spaces:
            return None
        assignment = assign_spaces_to_regions(regions, config, rng=rng)
    if assignment is None:
        return None

    # 3. Build allocation
    allocation = []
    for idx, sid in assignment.items():
        space_type = extract_type_from_instance_id(sid)
        allocation.append({
            "space_id": sid,
            "name": space_type.replace("_", " ").title(),
            "type": space_type,
            "cell_ids": regions[idx].cell_ids(),
        })

    # 4. Derive doors
    doors = derive_doors(regions, assignment, config, rng=rng)

    # 5. Derive windows
    windows = derive_windows(
        regions, assignment, grid_rows, grid_cols, rng=rng,
    )

    # 6. Validate with evaluator
    if validate:
        response_data = {
            "response": {
                "allocation": allocation,
                "doors": doors,
                "windows": windows,
            }
        }
        try:
            space_shells, grid_shell, door_list, space_types, window_list = extract_topology(
                response_data, grid_rows, grid_cols, geometry_engine="grid"
            )
            # Force grid engine for evaluator (avoid topologicpy dependency)
            from gridplan_eval.geometry._factory import create_geometry_engine
            geometry = create_geometry_engine("grid", grid_rows, grid_cols)
            evaluator = Evaluator(config, geometry=geometry)
            result = evaluator.evaluate(
                space_shells=space_shells,
                grid_shell=grid_shell,
                doors=door_list,
                windows=window_list,
                space_types=space_types,
            )
            if result.constraints_passed < result.constraints_total:
                return None
        except Exception:
            return None

    # 7. Render text format
    text = render_text_grid(allocation, doors, windows, grid_rows, grid_cols)

    return {
        "allocation": allocation,
        "doors": doors,
        "windows": windows,
        "text": text,
        "config_path": config_path,
        "passed": True,
    }


def generate_batch(
    config: EvalConfig | str,
    count: int,
    seed: int = 42,
    max_attempts_per_sample: int = 50,
) -> list[dict]:
    """Generate a batch of valid synthetic floor plans.

    Args:
        config: EvalConfig or path to YAML.
        count: Number of valid examples to generate.
        seed: Random seed for reproducibility.
        max_attempts_per_sample: Max generation attempts per valid example.

    Returns:
        List of valid floor plan dicts.
    """
    if isinstance(config, str):
        config = load_config(config)

    rng = random.Random(seed)
    results = []
    total_attempts = 0

    while len(results) < count:
        total_attempts += 1
        if total_attempts > count * max_attempts_per_sample:
            print(
                f"Warning: reached {total_attempts} attempts with only "
                f"{len(results)}/{count} valid examples. Stopping."
            )
            break

        sample = generate_one(config, rng=rng, validate=True)
        if sample is not None:
            results.append(sample)
            if len(results) % 10 == 0:
                print(
                    f"Generated {len(results)}/{count} valid examples "
                    f"({total_attempts} total attempts, "
                    f"{total_attempts / len(results):.1f} attempts/valid)"
                )

    return results


def save_jsonl(samples: list[dict], output_path: str | Path) -> None:
    """Save samples as JSONL (evaluator-compatible format)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        for i, sample in enumerate(samples):
            entry = {
                "id": f"synth-{i:05d}",
                "model_name": "synthetic",
                "grid_info": {
                    "row_count": _infer_grid_rows(sample["allocation"]),
                    "col_count": _infer_grid_cols(sample["allocation"]),
                },
                "response": {
                    "allocation": sample["allocation"],
                    "doors": sample["doors"],
                    "windows": sample["windows"],
                },
            }
            f.write(json.dumps(entry) + "\n")


def _infer_grid_rows(allocation: list[dict]) -> int:
    max_row = 0
    for alloc in allocation:
        for cid in alloc["cell_ids"]:
            r = int(cid.split(";")[0])
            if r > max_row:
                max_row = r
    return max_row + 1


def _infer_grid_cols(allocation: list[dict]) -> int:
    max_col = 0
    for alloc in allocation:
        for cid in alloc["cell_ids"]:
            c = int(cid.split(";")[1])
            if c > max_col:
                max_col = c
    return max_col + 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate synthetic floor plan data")
    parser.add_argument("config", help="Path to config YAML")
    parser.add_argument("-n", "--count", type=int, default=10, help="Number of examples")
    parser.add_argument("-s", "--seed", type=int, default=42, help="Random seed")
    parser.add_argument("-o", "--output", default="data/synthetic.jsonl", help="Output JSONL path")
    parser.add_argument("--text-dir", default=None, help="Directory to save text files")

    args = parser.parse_args()

    print(f"Generating {args.count} examples from {args.config}...")
    samples = generate_batch(args.config, args.count, seed=args.seed)
    print(f"Generated {len(samples)} valid examples.")

    save_jsonl(samples, args.output)
    print(f"Saved JSONL to {args.output}")

    if args.text_dir:
        text_dir = Path(args.text_dir)
        text_dir.mkdir(parents=True, exist_ok=True)
        for i, sample in enumerate(samples):
            (text_dir / f"synth_{i:05d}.txt").write_text(sample["text"])
        print(f"Saved text files to {args.text_dir}")
