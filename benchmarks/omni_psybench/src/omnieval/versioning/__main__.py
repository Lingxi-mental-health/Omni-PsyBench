"""Offline catalog inspection and comparison of content-bound runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .catalog import catalog, read_json, resolve_release
from .identity import compare_identities


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    show = commands.add_parser("show")
    show.add_argument("release")
    compare = commands.add_parser("compare")
    compare.add_argument("left", type=Path)
    compare.add_argument("right", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "list":
            data = catalog()
            result = {
                "releases": list(data["releases"]),
                "planned_standards": [
                    key
                    for key, value in data["standards"].items()
                    if value["status"] == "planned"
                ],
                "candidate_standards": [
                    key
                    for key, value in data["standards"].items()
                    if value["status"] == "candidate"
                ],
            }
        elif args.command == "show":
            result = resolve_release(args.release)
        else:
            result = compare_identities(read_json(args.left), read_json(args.right))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
