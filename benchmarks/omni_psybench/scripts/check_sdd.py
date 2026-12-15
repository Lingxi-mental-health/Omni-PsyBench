"""Check maintained SDD documents, rule parity and software version agreement."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check(root: Path) -> list[str]:
    errors = []
    paths = [
        root / "AGENTS.md",
        root / "CLAUDE.md",
        root / "docs/index.md",
        root / "docs/architecture-contract.md",
        root / "changelog.md",
    ]
    for scope in ("docs", "src/omnieval"):
        paths.extend([root / scope / "AGENTS.md", root / scope / "CLAUDE.md"])
    for directory in (
        "docs/specs/evaluation",
        "docs/specs/repository",
        "docs/changes/evaluation",
        "docs/changes/repository",
        "docs/adr/evaluation",
        "docs/guides",
        "docs/_templates",
    ):
        paths.extend((root / directory).rglob("*.md"))
    for path in paths:
        if not path.is_file():
            errors.append(f"Missing entrypoint: {path.relative_to(root)}")
            continue
        try:
            raw = path.read_bytes()
            text = raw.decode("utf-8")
        except UnicodeError:
            errors.append(f"Not UTF-8: {path.name}")
            continue
        if b"\r" in raw or not raw.endswith(b"\n"):
            errors.append(f"Expected LF and final newline: {path.name}")
        if any(line.rstrip() != line for line in text.splitlines()):
            errors.append(f"Trailing whitespace: {path.name}")
        if sum(line.startswith("```") for line in text.splitlines()) % 2:
            errors.append(f"Unbalanced fences: {path.name}")
        for target in re.findall(r"\]\(([^)]+)\)", text):
            if "://" in target or target.startswith("#"):
                continue
            if not (path.parent / target.split("#")[0]).resolve().exists():
                errors.append(f"Broken link: {path.name}: {target}")
    for scope in (root, root / "docs", root / "src/omnieval"):
        if (scope / "AGENTS.md").is_file() and (scope / "CLAUDE.md").is_file():
            if (scope / "AGENTS.md").read_bytes() != (scope / "CLAUDE.md").read_bytes():
                errors.append(f"Rule parity mismatch: {scope.name}")
    spec = root / "docs/specs/evaluation/versioned-evaluation/spec.md"
    if spec.is_file():
        source = spec.read_text(encoding="utf-8")
        for number in range(1, 15):
            if f"| OPE-{number:02} |" not in source:
                errors.append(f"Missing acceptance requirement OPE-{number:02}")
    package = re.search(
        r'^version = "([^"]+)"', (root / "pyproject.toml").read_text(), re.M
    )
    exported = re.search(
        r'^__version__ = "([^"]+)"', (root / "src/omnieval/__init__.py").read_text(), re.M
    )
    if not package or not exported or package.group(1) != exported.group(1):
        errors.append("Software version mismatch")
    return errors


def main() -> int:
    errors = check(ROOT)
    for error in errors:
        print(error)
    print(
        f"SDD checks: {'FAIL' if errors else 'PASS'}; historical docs/clinical claims not checked"
    )
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
