"""Reward functions for RLVR training.

Standalone module for computing constraint-based rewards from
generated floor plan completions. Used by rlvr.py's GRPOTrainer.

Each reward function takes (prompts, completions, **kwargs) -> list[float]
as required by trl's GRPOTrainer reward_funcs API.
"""

from __future__ import annotations

import re
from collections import defaultdict


CELL_PATTERN = re.compile(r"\((\d+);(\d+)\)(\w+)")


def _extract_prompt_text(prompt) -> str:
    """Extract user message text from prompt (may be str or chat messages)."""
    if isinstance(prompt, list):
        return next(
            (m["content"] for m in prompt if m["role"] == "user"), "")
    return prompt


def _extract_completion_text(completion) -> str:
    """Extract assistant text from completion (may be str or chat messages)."""
    if isinstance(completion, list):
        return next(
            (m["content"] for m in completion if m["role"] == "assistant"), "")
    return completion


def _parse_grid_from_prompt(prompt_text: str) -> tuple[int, int, int]:
    """Extract rows, cols, num_spaces from prompt text.

    Works for both generic (SPC_N) and typed (BDR_1, COR_1) prompts
    by counting rows in the Required Spaces table.
    """
    rows_m = re.search(r"(\d+)\s*rows", prompt_text)
    cols_m = re.search(r"(\d+)\s*columns", prompt_text)
    rows = int(rows_m.group(1)) if rows_m else 10
    cols = int(cols_m.group(1)) if cols_m else 10

    # Count spaces from the table (works for both SPC_N and typed IDs)
    space_rows = re.findall(r"^\|\s*(\w+_\d+)\s*\|", prompt_text, re.MULTILINE)
    num_spaces = len(space_rows) if space_rows else 5

    return rows, cols, num_spaces


def _parse_completion(prompt, completion):
    """Shared parse logic for reward functions.

    Returns (cells, overlaps, rows, cols, num_spaces).
    """
    prompt_text = _extract_prompt_text(prompt)
    completion_text = _extract_completion_text(completion)

    rows, cols, num_spaces = _parse_grid_from_prompt(prompt_text)

    # Parse cells from LAYOUT section only (avoid matching cells in DOORS)
    layout_text = completion_text.split("DOORS:")[0] if "DOORS:" in completion_text else completion_text

    cells: dict[tuple[int, int], str] = {}
    overlaps = 0
    for m in CELL_PATTERN.finditer(layout_text):
        r, c, code = int(m.group(1)), int(m.group(2)), m.group(3)
        key = (r, c)
        if key in cells:
            overlaps += 1
        cells[key] = code

    return cells, overlaps, rows, cols, num_spaces


def _get_expected_ids(prompt) -> set[str]:
    """Extract expected space IDs from the prompt's Required Spaces table."""
    prompt_text = _extract_prompt_text(prompt)
    return set(re.findall(r"^\|\s*(\w+_\d+)\s*\|", prompt_text, re.MULTILINE))


# ---------------------------------------------------------------------------
# Individual reward functions
# ---------------------------------------------------------------------------

def coverage_reward(prompts, completions, **kwargs) -> list[float]:
    """Fraction of expected grid cells allocated (0-1)."""
    rewards = []
    for prompt, completion in zip(prompts, completions):
        cells, _, rows, cols, _ = _parse_completion(prompt, completion)
        expected = rows * cols
        valid = sum(1 for r, c in cells if 0 <= r < rows and 0 <= c < cols)
        rewards.append(valid / expected if expected > 0 else 0.0)
    return rewards


def overlap_reward(prompts, completions, **kwargs) -> list[float]:
    """1.0 if no overlapping cells, 0.0 otherwise."""
    rewards = []
    for prompt, completion in zip(prompts, completions):
        cells, overlaps, _, _, _ = _parse_completion(prompt, completion)
        rewards.append(1.0 if overlaps == 0 and cells else 0.0)
    return rewards


def presence_reward(prompts, completions, **kwargs) -> list[float]:
    """Fraction of required spaces actually present (0-1)."""
    rewards = []
    for prompt, completion in zip(prompts, completions):
        cells, _, _, _, _ = _parse_completion(prompt, completion)
        expected_ids = _get_expected_ids(prompt)
        if not cells or not expected_ids:
            rewards.append(0.0)
            continue
        present = set(cells.values()) & expected_ids
        rewards.append(len(present) / len(expected_ids))
    return rewards


def contiguity_reward(prompts, completions, **kwargs) -> list[float]:
    """Fraction of spaces that form connected regions (0-1)."""
    rewards = []
    for prompt, completion in zip(prompts, completions):
        cells, _, _, _, _ = _parse_completion(prompt, completion)
        if not cells:
            rewards.append(0.0)
            continue

        by_code = defaultdict(set)
        for (r, c), code in cells.items():
            by_code[code].add((r, c))

        contiguous_count = 0
        for code, cell_set in by_code.items():
            start = next(iter(cell_set))
            visited = set()
            queue = [start]
            while queue:
                curr = queue.pop()
                if curr in visited:
                    continue
                visited.add(curr)
                cr, cc = curr
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nb = (cr + dr, cc + dc)
                    if nb in cell_set and nb not in visited:
                        queue.append(nb)
            if visited == cell_set:
                contiguous_count += 1

        rewards.append(contiguous_count / len(by_code))
    return rewards


def combined_reward(prompts, completions, **kwargs) -> list[float]:
    """Gated reward: coverage * (overlap + presence + contiguity).

    Range [0, 3]. Coverage acts as a gate — if coverage is low,
    other rewards are scaled down proportionally.
    """
    c = coverage_reward(prompts, completions, **kwargs)
    o = overlap_reward(prompts, completions, **kwargs)
    p = presence_reward(prompts, completions, **kwargs)
    t = contiguity_reward(prompts, completions, **kwargs)
    return [ci * (oi + pi + ti) for ci, oi, pi, ti in zip(c, o, p, t)]


# Registry for lookup by name
REWARD_FUNCTIONS = {
    "combined": combined_reward,
    "coverage": coverage_reward,
    "overlap": overlap_reward,
    "presence": presence_reward,
    "contiguity": contiguity_reward,
}
