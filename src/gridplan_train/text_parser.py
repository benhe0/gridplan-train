"""Standalone text grid parser adapter.

Converts text grid format (LAYOUT/DOORS/WINDOWS sections with (row;col)CODE tokens)
to the JSON structure that gridplan-eval's evaluator expects.

Ported from prompt-ui's text_grid_parser.py — no prompt-ui dependencies.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field


# --- Regex patterns (from prompt-ui text_grid_parser.py) ---

# Cell entries: (row;col)CODE or (row,col)CODE
CELL_PATTERN = re.compile(r"\((\d+)[;,](\d+)\)(\w+)")

# Door connections: (row;col)CODE - (row;col)CODE
DOOR_PATTERN = re.compile(
    r"\((\d+)[;,](\d+)\)(\w+)\s*[-–—]\s*\((\d+)[;,](\d+)\)(\w+)"
)

# Window placements: (row;col)edge
WINDOW_PATTERN = re.compile(
    r"\((\d+)[;,](\d+)\)\s*(top|right|bottom|left)", re.IGNORECASE
)


@dataclass
class ParseResult:
    """Result of parsing text grid output."""

    success: bool
    allocation: list[dict] = field(default_factory=list)
    doors: list[dict] = field(default_factory=list)
    windows: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None


def extract_section(text: str, section_name: str) -> str | None:
    """Extract a named section (LAYOUT, DOORS, WINDOWS) from text.

    Handles formats like:
    - LAYOUT:
    - ## LAYOUT
    - **LAYOUT:**
    """
    patterns = [
        rf"(?:^|\n)\s*{section_name}\s*:\s*([\s\S]*?)(?=\n\s*[A-Z]{{2,}}\s*:|$)",
        rf"(?:^|\n)\s*#{{1,6}}\s*{section_name}:?\s*\n([\s\S]*?)(?=\n\s*#{{1,6}}\s*[A-Z]|$)",
        rf"(?:^|\n)\s*\*\*{section_name}:?\*\*\s*([\s\S]*?)(?=\n\s*\*\*[A-Z]+|$)",
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1).strip()

    return None


def _code_to_instance_id(code: str) -> tuple[str, str]:
    """Convert a short code like OWA_1 to instance ID like open_work_area_1.

    For training, the codes in the text output ARE the instance IDs
    (e.g., meeting_1, circulation_1). Short codes like OWA_1 need mapping,
    but since the synthetic generator will use the full instance ID as the code,
    we just lowercase and return as-is.

    Returns:
        Tuple of (instance_id, space_type)
    """
    code_lower = code.lower()
    # Extract type: everything before the last _N suffix
    parts = code_lower.rsplit("_", 1)
    if len(parts) == 2 and parts[1].isdigit():
        return code_lower, parts[0]
    # No numeric suffix — treat the whole code as the type
    return f"{code_lower}_1", code_lower


def parse_text_grid(text: str) -> ParseResult:
    """Parse text grid output into structured JSON format.

    Expects format:
        LAYOUT:
        (0;0)CODE_1 (0;1)CODE_1 (0;2)CODE_2 ...

        DOORS:
        (r;c)CODE_1 - (r;c)CODE_2
        ...

        WINDOWS:
        (r;c)edge
        ...

    Returns:
        ParseResult with allocation, doors, and windows in evaluator JSON format.
    """
    if not text or not text.strip():
        return ParseResult(success=False, error="Empty input")

    warnings: list[str] = []

    # --- Parse LAYOUT ---
    layout_text = extract_section(text, "LAYOUT")
    if not layout_text:
        # Try the whole text if no section marker
        if CELL_PATTERN.search(text):
            layout_text = text
            warnings.append("No LAYOUT section found, parsing entire text")
        else:
            return ParseResult(success=False, error="No LAYOUT section or cell patterns found")

    # Group cells by code
    cells_by_code: dict[str, list[str]] = defaultdict(list)
    for match in CELL_PATTERN.finditer(layout_text):
        row, col, code = match.groups()
        cell_id = f"{row};{col}"
        cells_by_code[code].append(cell_id)

    if not cells_by_code:
        return ParseResult(success=False, error="No cell patterns found in LAYOUT")

    # Build allocation array
    allocation = []
    code_to_space_id: dict[str, str] = {}

    for code, cell_ids in cells_by_code.items():
        instance_id, space_type = _code_to_instance_id(code)
        code_to_space_id[code] = instance_id

        allocation.append({
            "space_id": instance_id,
            "name": space_type.replace("_", " ").title(),
            "type": space_type,
            "cell_ids": sorted(cell_ids, key=lambda c: tuple(map(int, c.split(";")))),
        })

    # Build cell-to-space lookup for door resolution
    cell_to_space: dict[str, str] = {}
    for alloc in allocation:
        for cid in alloc["cell_ids"]:
            cell_to_space[cid] = alloc["space_id"]

    # --- Parse DOORS ---
    doors = []
    doors_text = extract_section(text, "DOORS")
    if not doors_text and DOOR_PATTERN.search(text):
        doors_text = text
        warnings.append("No DOORS section found, parsing door patterns from full text")

    if doors_text:
        for match in DOOR_PATTERN.finditer(doors_text):
            src_row, src_col, src_code, tgt_row, tgt_col, tgt_code = match.groups()
            src_cell = f"{src_row};{src_col}"
            tgt_cell = f"{tgt_row};{tgt_col}"

            # Resolve space IDs: try code mapping first, then cell lookup
            src_space = code_to_space_id.get(src_code) or cell_to_space.get(src_cell)
            tgt_space = code_to_space_id.get(tgt_code) or cell_to_space.get(tgt_cell)

            if not src_space:
                warnings.append(f"Could not resolve source space for '{src_code}' at {src_cell}")
                continue
            if not tgt_space:
                warnings.append(f"Could not resolve target space for '{tgt_code}' at {tgt_cell}")
                continue

            doors.append({
                "source_space_id": src_space,
                "target_space_id": tgt_space,
                "source_cell_id": src_cell,
                "target_cell_id": tgt_cell,
            })

    # --- Parse WINDOWS ---
    windows = []
    windows_text = extract_section(text, "WINDOWS")
    if not windows_text and WINDOW_PATTERN.search(text):
        windows_text = text
        warnings.append("No WINDOWS section found, parsing window patterns from full text")

    if windows_text:
        for match in WINDOW_PATTERN.finditer(windows_text):
            row, col, edge = match.groups()
            cell_id = f"{row};{col}"
            windows.append({
                "cell_id": cell_id,
                "edge": edge.lower(),
            })

    return ParseResult(
        success=True,
        allocation=allocation,
        doors=doors,
        windows=windows,
        warnings=warnings,
    )


def text_to_response_json(text: str) -> dict | None:
    """Convert text grid output to the JSON response dict that gridplan-eval expects.

    Returns the dict in the format expected by extract_topology():
        {
            "response": {
                "allocation": [...],
                "doors": [...],
                "windows": [...]
            }
        }

    Returns None if parsing fails.
    """
    result = parse_text_grid(text)
    if not result.success:
        return None

    return {
        "response": {
            "allocation": result.allocation,
            "doors": result.doors,
            "windows": result.windows,
        }
    }


def render_text_grid(
    allocation: list[dict],
    doors: list[dict],
    windows: list[dict],
    grid_rows: int,
    grid_cols: int,
) -> str:
    """Render structured allocation/doors/windows as text grid format.

    This is the inverse of parse_text_grid — used by the synthetic generator
    to produce training examples.

    Args:
        allocation: List of {space_id, name, type, cell_ids} dicts
        doors: List of {source_space_id, target_space_id, source_cell_id, target_cell_id} dicts
        windows: List of {cell_id, edge} dicts
        grid_rows: Number of rows in the grid
        grid_cols: Number of columns in the grid

    Returns:
        Text grid string with LAYOUT, DOORS, WINDOWS sections
    """
    # Build cell-to-code mapping
    # Use the space_id directly as the code (e.g., meeting_1, circulation_1)
    cell_to_code: dict[tuple[int, int], str] = {}
    for alloc in allocation:
        code = alloc["space_id"]
        for cell_id in alloc["cell_ids"]:
            r, c = map(int, cell_id.split(";"))
            cell_to_code[(r, c)] = code

    # --- LAYOUT ---
    layout_lines = []
    for r in range(grid_rows):
        row_cells = []
        for c in range(grid_cols):
            code = cell_to_code.get((r, c), "???")
            row_cells.append(f"({r};{c}){code}")
        layout_lines.append(" ".join(row_cells))

    # --- DOORS ---
    door_lines = []
    # Build cell-to-space lookup for code resolution
    cell_to_space: dict[str, str] = {}
    for alloc in allocation:
        for cid in alloc["cell_ids"]:
            cell_to_space[cid] = alloc["space_id"]

    for door in doors:
        src_cell = door["source_cell_id"]
        tgt_cell = door["target_cell_id"]
        src_code = cell_to_space.get(src_cell, door["source_space_id"])
        tgt_code = cell_to_space.get(tgt_cell, door["target_space_id"])
        sr, sc = src_cell.split(";")
        tr, tc = tgt_cell.split(";")
        door_lines.append(f"({sr};{sc}){src_code} - ({tr};{tc}){tgt_code}")

    # --- WINDOWS ---
    window_lines = []
    for w in windows:
        r, c = w["cell_id"].split(";")
        window_lines.append(f"({r};{c}){w['edge']}")

    # Assemble
    parts = [f"LAYOUT:\n" + "\n".join(layout_lines)]

    if door_lines:
        parts.append(f"DOORS:\n" + "\n".join(door_lines))
    else:
        parts.append("DOORS:")

    if window_lines:
        parts.append(f"WINDOWS:\n" + "\n".join(window_lines))
    else:
        parts.append("WINDOWS:")

    return "\n\n".join(parts)
