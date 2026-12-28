"""Reject retired entrypoints and imports in the final source layout."""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RETIRED = (
    'harness', 'harness_panel', 'prompts_cn', 'omnieval.main',
    'omnieval.normalize', 'omnieval.metrics', 'omnieval.orchestrator',
    'omnieval.data_adapter', 'omnieval.chat_client', 'omnieval.manifest',
    'omnieval.aggregate', 'omnieval.intake', 'omnieval.report_md',
    'omnieval.export_excel', 'omnieval.stage_router', 'omnieval.rescore',
)


def retired(name: str) -> bool:
    return any(name == old or name.startswith(old + '.') for old in RETIRED)


def check(root: Path) -> list[str]:
    errors = []
    for name in ('harness', 'harness_panel', 'audio_eval', 'src/harness', 'src/harness_panel', 'src/prompts_cn'):
        if (root / name).exists():
            errors.append(f'Retired directory: {name}')
    for path in (root / 'configs').glob('*.yaml'):
        errors.append(f'Retired config alias: {path.name}')
    source = root / 'src'
    for path in source.rglob('*.py'):
        if 'assets' in path.parts or '__pycache__' in path.parts:
            continue  # Frozen provenance snapshots are not executable source owners.
        relative = path.relative_to(source).with_suffix('')
        module = '.'.join(relative.parts)
        package = module.rpartition('.')[0]
        if retired(module):
            errors.append(f'Retired source module: {module}')
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ''
                if node.level:
                    base = importlib.util.resolve_name('.' * node.level + base, package)
                names = [base, *(base + '.' + alias.name for alias in node.names)]
            for name in names:
                if retired(name):
                    errors.append(f'{path.relative_to(root)}:{node.lineno}: retired import {name}')
    return errors


def main() -> int:
    errors = check(ROOT)
    for error in errors:
        print(error)
    print('Layout checks: ' + ('FAIL' if errors else 'PASS'))
    return int(bool(errors))


if __name__ == '__main__':
    raise SystemExit(main())
