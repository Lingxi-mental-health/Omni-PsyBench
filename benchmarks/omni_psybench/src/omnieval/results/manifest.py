"""任务台账：run_manifest.json —— run_id（运行目录唯一）+ 逐次 task_id 记录。

增量追加会让多次调用写入同一运行目录，本模块负责：沿用已有目录的 run_id、
为每次调用追加一条可追溯的 task 记录（含全部输入与结果计数）。
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

MANIFEST_NAME = "run_manifest.json"


def new_id() -> str:
    return uuid.uuid4().hex


def _now() -> str:
    # Match events.jsonl and logs/run.log: explicit UTC stays unambiguous when
    # artifacts are moved across machines or compared in the HTML report.
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_or_init(
    run_root: Path,
    *,
    run_id: Optional[str] = None,
    model: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """读取运行目录已有台账（沿用其 run_id）；不存在则新建。"""
    path = Path(run_root) / MANIFEST_NAME
    if path.exists():
        from omnieval.versioning.catalog import read_json
        manifest = read_json(path)
        if not isinstance(manifest.get("run_id"), str) or not isinstance(manifest.get("tasks"), list):
            raise ValueError("Invalid run manifest; preserve it and use a new directory")
        if model:
            manifest["model"] = model
        return manifest
    return {
        "run_id": run_id or new_id(),
        "created_at": _now(),
        "model": model or {},
        "tasks": [],
    }


def start_task(
    manifest: Dict[str, Any],
    *,
    task_id: str,
    inputs: Dict[str, Any],
) -> Dict[str, Any]:
    """追加一条 running 状态的 task 记录并返回它（后续用 finish_task 收尾）。"""
    record: Dict[str, Any] = {
        "task_id": task_id,
        "started_at": _now(),
        "finished_at": None,
        "status": "running",
        **inputs,
    }
    manifest.setdefault("tasks", []).append(record)
    return record


def finish_task(
    record: Dict[str, Any],
    *,
    completed: int,
    failed: int,
    scored: Optional[Dict[str, List[int]]] = None,
) -> None:
    record["finished_at"] = _now()
    record["status"] = "failed" if failed else "completed"
    record["completed"] = completed
    record["failed"] = failed
    if scored is not None:
        record["scored"] = scored


def save(run_root: Path, manifest: Dict[str, Any]) -> None:
    path = Path(run_root) / MANIFEST_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
