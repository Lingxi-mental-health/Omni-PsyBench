"""Launch the separately pinned native engines without writing into package assets."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from omnieval.paths import asset_path, engine_path, project_root


def command(kind: str, arguments: list[str], *, bun: str | None = None) -> tuple[list[str], dict[str, str]]:
    if kind not in ('agent', 'panel'):
        raise ValueError('Unknown engine kind')
    logical = 'harness' if kind == 'agent' else 'harness_panel'
    source = engine_path(logical + '/opencode') / 'packages/opencode'
    if not (source / 'src/index.ts').is_file():
        raise FileNotFoundError(f'Initialize the pinned engine at {source.parent.parent}')
    env = os.environ.copy()
    env['PATH'] = str(Path.home() / '.bun/bin') + os.pathsep + env.get('PATH', '')
    executable = bun or shutil.which('bun', path=env['PATH'])
    if executable is None:
        raise FileNotFoundError('Bun is required to run the native opencode engine')
    # Local dotenv remains supported in a base install; local file values retain the original shell launcher precedence.
    from dotenv import dotenv_values

    paths = [project_root() / '.env']
    if kind == 'panel':
        paths.insert(0, project_root().parent / '.env')
    values = {}
    for path in paths:
        if path.is_file():
            values.update({key: value for key, value in dotenv_values(path).items() if value is not None})
    env = {**env, **values}
    state = project_root() / 'exp/runs/.engines' / kind
    for role in ('CONFIG', 'DATA', 'CACHE', 'STATE'):
        directory = state / role.lower()
        directory.mkdir(parents=True, exist_ok=True)
        env['XDG_' + role + '_HOME'] = str(directory)
    env['OPENCODE_CONFIG'] = str(asset_path(logical + '/opencode.jsonc'))
    return [executable, 'run', '--cwd', str(source), '--conditions=browser', 'src/index.ts', *arguments], env


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit('usage: python -m omnieval.harnesses.opencode.launcher agent|panel [arguments]')
    cmd, env = command(sys.argv[1], sys.argv[2:])
    try:
        return subprocess.run(cmd, env=env, timeout=3600).returncode
    except subprocess.TimeoutExpired as exc:
        raise SystemExit('Native engine timed out after 3600 seconds') from exc


if __name__ == '__main__':
    raise SystemExit(main())
