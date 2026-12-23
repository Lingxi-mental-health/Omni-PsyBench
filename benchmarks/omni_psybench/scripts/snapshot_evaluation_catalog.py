"""Generate a new catalog snapshot; existing snapshots are never overwritten."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def snapshot(root: Path) -> dict:
    from omnieval.paths import asset_path

    package_root = root / "src/omnieval"

    def locate(path: Path) -> Path:
        return asset_path(path.relative_to(root).as_posix(), root=package_root)

    def discover(prefix: str, pattern: str) -> list[Path]:
        physical = locate(root / prefix)
        return [root / prefix / p.relative_to(physical) for p in physical.rglob(pattern)]

    def assets(paths: list[Path]) -> dict[str, str]:
        return {
            p.relative_to(root).as_posix(): hashlib.sha256(locate(p).read_bytes()).hexdigest()
            for p in sorted(paths)
        }

    standards = {
        "omnipsyeval/0.5.0": {
            "id": "omnipsyeval/0.5.0",
            "status": "supported",
            "source_tag": "omnieval-v0.5",
            "source_commit": "c9dc12f5beae6cde2a8b4cb3ef75f37ff2f0211b",
            "prompt_set": "rubrics-v0.5",
            "assets": assets(
                [root / "omnieval/normalize.py", root / "omnieval/metrics/registry.py"]
            ),
        },
        "omnipsyeval/1.0.0": {
            "id": "omnipsyeval/1.0.0",
            "status": "candidate",
            "source": {
                "reference_commit": "72558233d061d8954a50cfba751f9ceb0f7d3706",
                "rubric_commit": "35fb0abc7631ec498b2bcb7294d16ac2a2b18a7e",
                "document": "评测标准设计 - 0920整理版",
            },
            "prompt_set": "rubrics-v1.0",
            "validation": {
                "status": "pending",
                "reason": "Human validity check (change plan 2026-10-29-v1.0-standard T6) not done; "
                "engineering candidate only, no release may be marked released.",
            },
            "assets": {
                relative: hashlib.sha256((package_root / relative).read_bytes()).hexdigest()
                for relative in ("evaluation/v1/registry.py", "evaluation/v1/normalize.py")
            },
        },
    }
    prompts = {
        "rubrics-v0.5": {
            "id": "rubrics-v0.5",
            "version": "0.5.0",
            "assets": assets(discover("prompts_cn", "*.txt")),
        }
    }
    # v1.0 assets have physical package-relative keys (no historical logical key).
    v1_root = "assets/prompts/rubric/zh-CN/1.0.0"
    prompts["rubrics-v1.0"] = {
        "id": "rubrics-v1.0",
        "version": "1.0.0",
        "root": v1_root,
        "source": {
            "path": "apps/annotation/rubrics_cn",
            "commit": "35fb0abc7631ec498b2bcb7294d16ac2a2b18a7e",
            "note": "Byte copy of the annotation rubric candidates; frozen, never edited in place.",
        },
        "assets": {
            f"{v1_root}/{p.name}": hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((package_root / v1_root).glob("*.txt"))
        },
    }
    harnesses = {}
    for key, agent, output, folder in [
        ("pipeline", None, "metrics", "omnieval"),
        ("judge", "omnieval-judge", "scores", "harness"),
        ("agent-v1", "omnieval-agent", "report-extract", "harness"),
        ("agent-v2", "omnieval-agent-v2", "report-extract", "harness"),
        ("agent-v3", "omnieval-agent-v3", "direct-json", "harness"),
        ("agent-v4", "omnieval-agent-v4", "direct-json", "harness"),
        ("panel", "omnieval-lead", "panel", "harness_panel"),
        ("verifier", "omnieval-verifier", "verified", "harness"),
    ]:
        files = []
        if agent:
            files = discover(folder + "/agent", "*")
            files = [p for p in files if locate(p).is_file() and p.suffix in (".md", ".json")]
            files += [root / folder / "opencode.jsonc", root / folder / "bin/oc"]
            if folder == "harness":
                files += [root / "harness/opencode-audio-file.patch"]
            if output == "report-extract":
                files += [root / "plan/OmniPsyEval_多模态咨询师_Agent_评测标准设计.md"]
        prompt_id = key + "-instructions-v1"
        prompts[prompt_id] = {
            "id": prompt_id,
            "version": "0.1.0",
            "assets": assets(files),
        }
        harnesses[key] = {
            "id": key,
            "version": "0.1.0",
            "agent": agent,
            "output": output,
            "prompt_set": prompt_id,
            "source_directory": folder,
        }
        harnesses[key]["modalities"] = ["text"] + (
            ["audio-only", "audio-text"]
            if key == "pipeline"
            else []
            if key in ("judge", "verifier")
            else ["audio-text"]
        )
        if agent:
            harnesses[key]["engine"] = {
                "path": folder + "/opencode",
                "revision": "5fb0d1cdb363ecafd55402c451c6634ed15b74b1"
                if key == "panel"
                else "84427f95a410360af27c09a75c0b4fa8ac94e309",
            }
        if key == "panel":
            harnesses[key]["critic_audio_direct"] = False
    modalities = {
        key: {
            "id": key,
            "version": "0.1.0",
            "scorer_transcript": tx,
            "scorer_audio": audio,
            "auxiliary_text_possible": True,
        }
        for key, tx, audio in [
            ("text", True, False),
            ("audio-only", False, True),
            ("audio-text", True, True),
        ]
    }
    releases = {}
    for harness in harnesses:
        supported = ["text"]
        if harness == "pipeline":
            supported += ["audio-only", "audio-text"]
        elif harness not in ("judge", "verifier"):
            supported += ["audio-text"]
        for modality in supported:
            key = f"v0.5/{harness}/{modality}"
            releases[key] = {
                "id": key,
                "status": "candidate",
                "standard": "omnipsyeval/0.5.0",
                "harness": harness,
                "modality": modality,
            }
    # v1.0 candidate scope (OPE-V1-09): pipeline text and audio-text only.
    for modality in ("text", "audio-text"):
        key = f"v1.0/pipeline/{modality}"
        releases[key] = {
            "id": key,
            "status": "candidate",
            "standard": "omnipsyeval/1.0.0",
            "harness": "pipeline",
            "modality": modality,
        }
    return {
        "schema_version": 1,
        "standards": standards,
        "prompt_sets": prompts,
        "harnesses": harnesses,
        "modalities": modalities,
        "releases": releases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = snapshot(Path(__file__).resolve().parents[1])
    with args.output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
