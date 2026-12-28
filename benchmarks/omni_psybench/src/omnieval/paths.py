"""Package resources and user-owned workspace paths, independent of the cwd."""
from __future__ import annotations

import json
import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = PACKAGE_DIR / 'assets'


def project_root() -> Path:
    """Use an explicit workspace, the source checkout, or the installed caller's cwd."""
    configured = os.environ.get('OMNIEVAL_WORKSPACE')
    if configured:
        return Path(configured).expanduser().resolve()
    if PACKAGE_DIR.parent.name == 'src' and (PACKAGE_DIR.parent.parent / 'pyproject.toml').is_file():
        return PACKAGE_DIR.parent.parent
    return Path.cwd().resolve()


def asset_path(logical_path: str, *, root: Path = PACKAGE_DIR) -> Path:
    """Resolve historical asset keys through a separate, confined location map."""
    if not isinstance(logical_path, str) or not logical_path or '\\' in logical_path:
        raise ValueError('Invalid asset path')
    logical = Path(logical_path)
    if logical.is_absolute() or '..' in logical.parts:
        raise ValueError('Invalid asset path')
    mapped = logical_path
    location_file = root / 'assets/locations.json'
    if location_file.is_file():
        locations = json.loads(location_file.read_text(encoding='utf-8'))
        if not isinstance(locations, dict):
            raise ValueError('Invalid asset locations')
        for prefix in sorted(locations, key=len, reverse=True):
            if logical_path == prefix or logical_path.startswith(prefix + '/'):
                target = locations[prefix]
                if not isinstance(target, str):
                    raise ValueError('Invalid asset location')
                mapped = target + logical_path[len(prefix):]
                break
    if '\\' in mapped or Path(mapped).is_absolute() or '..' in Path(mapped).parts:
        raise ValueError('Invalid asset location')
    resolved = (root / mapped).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError('Asset path escapes root')
    return resolved


def engine_path(logical_path: str) -> Path:
    locations = {'harness/opencode': 'opencode_agent', 'harness_panel/opencode': 'opencode_panel'}
    if logical_path not in locations:
        raise ValueError('Unknown engine identity')
    return project_root() / 'third_party' / locations[logical_path]


def run_root(kind: str) -> Path:
    """Canonical writable area for a method's run artifacts."""
    if kind not in {"pipeline", "agent", "judge", "panel", "audio_eval"}:
        raise ValueError("Unknown run kind")
    return project_root() / "exp" / "runs" / kind
