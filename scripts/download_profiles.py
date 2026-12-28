"""Restore the evaluation inputs from the manually gated Omni-PsyBench dataset."""

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1] / "profiles"
REPO = "Lyncia/omni-psybench-dataset"
PROFILE_IDS = (
    "mom_5_1_2_06",
    "mom_8_2_3_03",
    "mom_1_1_2_05",
    "mom_3_1_3_07",
    "mom_2_3_4_04",
    "mom_2_2_3_06",
    "mom_8_2_1_03",
    "mom_4_1_3_05",
    "mom_7_3_1_06",
    "mom_6_2_3_01",
    "cpsycounr_mild_55_50",
    "cpsycounr_mild_55_32",
    "cpsycounr_mild_55_46",
    "cpsycounr_mild_55_44",
    "cpsycounr_mild_55_07",
    "cpsycounr_mild_55_13",
    "cpsycounr_mild_55_40",
    "cpsycounr_mild_55_28",
    "cpsycounr_mild_55_16",
    "cpsycounr_mild_55_22",
    "cpsycounr_mild_55_43",
    "cpsycounr_mild_55_52",
    "cpsycounr_mild_55_39",
    "cpsycounr_mild_55_38",
    "cpsycounr_mild_55_35",
    "cpsycounr_mild_55_11",
    "cpsycounr_mild_55_23",
    "cpsycounr_mild_55_36",
    "cpsycounr_mild_55_54",
    "cpsycounr_mild_55_27",
)


def restore(source: Path, root: Path = ROOT) -> None:
    data = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Expected a test profile object")
    corpus, meta = data.get("benchmark"), data.get("manifest")
    if not isinstance(corpus, dict) or not isinstance(meta, dict):
        raise ValueError("Missing benchmark or manifest")
    for rows in (corpus.get("personas"), meta.get("profiles")):
        if not isinstance(rows, list) or len(rows) != len(PROFILE_IDS):
            raise ValueError("Unexpected evaluation profile count")
        for row, pid in zip(rows, PROFILE_IDS, strict=True):
            if not isinstance(row, dict) or row.get("profile_id") != pid:
                raise ValueError("Evaluation profile IDs or ordering changed")
    if meta.get("count") != len(PROFILE_IDS):
        raise ValueError("Manifest count mismatch")
    for row in meta["profiles"]:
        pid = row["profile_id"]
        if row.get("file") != f"profiles_{pid}.json" or row.get("selector") != f"mom/{pid}":
            raise ValueError("Invalid profile filename or selector")
    manifest = {key: meta[key] for key in ("count", "difficulty_counts", "profiles")}
    outputs = {
        "manifest.json": manifest,
        "profiles_zl30.json": corpus,
        **{
            f"profiles/profiles_{row['profile_id']}.json": dict(corpus, personas=[row])
            for row in corpus["personas"]
        },
    }
    if root.is_symlink() or (root / "profiles").is_symlink():
        raise ValueError("Profile directories must not be symlinks")
    (root / "profiles").mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, obj in outputs.items():
        path = root / name
        content = json.dumps(obj, ensure_ascii=False, indent=2)
        if name != "manifest.json":
            content += "\n"
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            try:
                tmp.write(content.encode("utf-8"))
                tmp.close()
                os.replace(tmp.name, path)
            finally:
                Path(tmp.name).unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, help="Already downloaded profiles_test.json")
    args = parser.parse_args()
    source = args.file
    if source is None:
        from huggingface_hub import hf_hub_download

        source = Path(hf_hub_download(
            repo_id=REPO,
            repo_type="dataset",
            filename="profiles_test.json",
            token=True,
            etag_timeout=20,
        ))
    restore(source)
    print(f"Restored {len(PROFILE_IDS)} evaluation profiles under {ROOT}")


if __name__ == "__main__":
    main()
