"""Fine-grained item alignment for the S1/S4 audio evaluation.

Each aligned rubric item is one correlation observation.  TES and CTRS are
intentionally excluded because the annotation labels/counts do not map
reliably to the current rubric.
"""
from __future__ import annotations

import functools
import json
import re
from pathlib import Path
from typing import Dict, Optional, Tuple


from omnieval.paths import project_root

PROJECT_DIR = project_root()
ANNOTATION_DIR = PROJECT_DIR / "outputs" / "annotation_from_mingcong"
GOLD_FILES = {
    "S1": ANNOTATION_DIR / "美慧·首次咨询session逐字稿-评估标注ver2.md",
    "S4": ANNOTATION_DIR / "美慧·第四次咨询session逐字稿-评估标注ver2.md",
}
SESSIONS = {"S1": "session_01", "S4": "session_04"}
ITEM_DIMS = ("WAI", "Ethics", "CCC_R", "Client_Coop", "PANAS", "HAM_D", "HAM_A")
EXCLUDED_DIMS = ("TES", "CTRS")

PANAS_POS = {
    "Interested", "Excited", "Strong", "Enthusiastic", "Proud", "Alert",
    "Inspired", "Determined", "Attentive", "Active",
}


def normalize_item(dim: str, key: str, value) -> Optional[float]:
    """Normalize one item to 0–10, consistently oriented as high=better."""
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    if dim in ("WAI", "Ethics"):
        return (max(1.0, min(5.0, x)) - 1.0) * 2.5
    if dim == "CCC_R":
        return None if x < 0 else max(0.0, min(4.0, x)) * 2.5
    if dim == "Client_Coop":
        return max(0.0, min(10.0, x))
    if dim in ("HAM_D", "HAM_A"):
        return (4.0 - max(0.0, min(4.0, x))) * 2.5
    if dim == "PANAS":
        bounded = max(1.0, min(5.0, x))
        return (bounded - 1.0) * 2.5 if key in PANAS_POS else (5.0 - bounded) * 2.5
    return None


_DIM_PATTERNS = (
    ("CCC_RS", r"CCC-?RS"), ("CCC_R", r"CCC-?R"), ("WAI", r"\bWAI\b"),
    ("Ethics", r"Ethics"), ("TES", r"\bTES\b"), ("CTRS", r"CTRS"),
    ("Goal", r"Goal"), ("Client_Coop", r"Client_Coop"), ("PANAS", r"PANAS"),
    ("HAM", r"HAM-?D\s*/\s*A|HAM-?D/A|抑郁焦虑"),
    ("HAM_D", r"HAM-?D"), ("HAM_A", r"HAM-?A"),
)


def _dimension_from_header(line: str) -> Optional[str]:
    for dim, pattern in _DIM_PATTERNS:
        if re.search(pattern, line):
            return dim
    return None


def _row_item_score(line: str) -> Optional[Tuple[str, int]]:
    cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
    if len(cells) < 2:
        return None
    first = cells[0]
    if re.fullmatch(r"\d+", first):
        item = first
    else:
        match = re.match(r"\**\s*(\d+)[\.、]", first)
        if not match:
            return None
        item = match.group(1)
    score = None
    for cell in cells[1:]:
        if re.fullmatch(r"-?\d+", cell):
            score = int(cell)
    return (item, score) if score is not None else None


@functools.lru_cache(maxsize=2)
def parse_gold_items(stage: str) -> Dict[str, Dict[str, int]]:
    lines = GOLD_FILES[stage].read_text(encoding="utf-8").splitlines()
    blocks = []
    current = None
    for line in lines:
        if re.match(r"^#{2,4}\s", line):
            dim = _dimension_from_header(line)
            if dim:
                current = (dim, [])
                blocks.append(current)
        elif current is not None:
            current[1].append(line)

    gold: Dict[str, Dict[str, int]] = {}
    for dim, body in blocks:
        if dim in ("CCC_RS", "TES", "CTRS", "Goal"):
            continue
        text = "\n".join(body)
        if dim == "PANAS":
            values = {}
            for pos_word, pos_score, neg_word, neg_score in re.findall(
                r"\|\s*\d+\s*\|\s*([A-Za-z]+)\s*\|\s*(\d+)\s*\|\s*([A-Za-z]+)\s*\|\s*(\d+)\s*\|",
                text,
            ):
                values[pos_word] = int(pos_score)
                values[neg_word] = int(neg_score)
            if values:
                gold[dim] = values
        elif dim == "HAM":
            parts = re.split(r"HAM-?A", text, maxsplit=1)
            for part, key in ((parts[0], "HAM_D"), (parts[1] if len(parts) > 1 else "", "HAM_A")):
                values = dict(filter(None, (_row_item_score(line) for line in part.splitlines())))
                if values:
                    gold[key] = values
        else:
            values = dict(filter(None, (_row_item_score(line) for line in body)))
            if values:
                gold.setdefault(dim, values)
    return gold


@functools.lru_cache(maxsize=512)
def _load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def model_items(run_dir: Path, visitor: str, stage: str, dim: str) -> Dict[str, object]:
    """Read fine items from either pipeline metric JSON or agent result JSON."""
    session_dir = Path(run_dir) / visitor / SESSIONS[stage]
    pipeline = _load_json(session_dir / f"{dim}.json")
    if pipeline is not None:
        items = pipeline.get("items") or []
    else:
        result = _load_json(session_dir / "result.json") or {}
        items = (((result.get("scores_raw") or {}).get("metrics") or {}).get(dim) or {}).get("items") or []
    return {
        str(item.get("item")): item.get("score")
        for item in items
        if isinstance(item, dict) and item.get("item") is not None
    }


def collect_item_pairs(run_dir: Path, visitor: str):
    """Return pooled normalized gold/model values plus alignment diagnostics."""
    gold_values, model_values = [], []
    counts = {}
    for stage in ("S1", "S4"):
        gold = parse_gold_items(stage)
        for dim in ITEM_DIMS:
            aligned = 0
            model = model_items(run_dir, visitor, stage, dim)
            for key, gold_score in (gold.get(dim) or {}).items():
                gold_norm = normalize_item(dim, key, gold_score)
                model_norm = normalize_item(dim, key, model.get(key))
                if gold_norm is None or model_norm is None:
                    continue
                gold_values.append(gold_norm)
                model_values.append(model_norm)
                aligned += 1
            counts[f"{dim}·{stage}"] = aligned
    return gold_values, model_values, counts
