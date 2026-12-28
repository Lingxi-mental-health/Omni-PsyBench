# Omni-PsyBench

Dynamic, multi-session benchmark for counseling models and agents. A simulated
client (driven by the 30 profiles in `../../profiles/`) talks to the model under
test for up to 12 sessions; a supervisor model decides phase transitions and
writes the post-session summaries the counselor sees instead of prior
transcripts; two independent judges score every course.

The paper reports the **text track**: at most 45 turns per session, judge scores
grouped into three therapy phases.

## Phases and scores

| Phase | Metrics |
|---|---|
| S1 (conceptualization) | WAI, TES, CCC-RS, goal formulation |
| S2 (intervention) | WAI, TES, CTRS |
| S3 (consolidation) | WAI, TES, goal attainment |

`Overall` is the unweighted mean of the phase scores on a 0–10 scale, as in the
official implementation. CCC-RS, goal formulation, goal attainment, CCS-R, crisis
handling, closure success, and client-side metrics are reported in separate
columns and excluded from `Overall`. Missing and non-applicable scores are
omitted, not zeroed, so the phase columns do not in general average to
`Overall`.

Two judges score each course independently and their scales differ, so results
are reported per judge and never averaged across judges.

## Install

```bash
pip install -e '.[live,dotenv]'
```

## Run

Offline smoke (no keys, no network, deterministic):

```bash
python -m omnieval.dynamic \
  --config configs/dynamic/dynamic_smoke.yaml \
  --run-dir ../../runs/dynamic_smoke
```

The 30-profile text track:

```bash
bash ../../scripts/run_omni_psybench.sh
```

or directly:

```bash
python -m omnieval.dynamic \
  --config configs/dynamic/dynamic_omni_psybench30.yaml \
  --profiles-root ../../profiles/profiles \
  --counselor-model "$COUNSELOR_MODEL" \
  --run-dir "$OUTPUT_ROOT/omni_psybench"
```

A run produces:

```text
<run-dir>/
├── events.jsonl              # canonical event stream
├── trace/                    # per-session HTML traces
├── evaluation_summary.json   # judge scores
├── dynamic_summary.json      # phase/aggregate view
└── report.html               # self-contained report
```

## Configuration

| File | Purpose |
|---|---|
| `configs/dynamic/dynamic_smoke.yaml` | Deterministic offline path, no network |
| `configs/dynamic/dynamic_omni_psybench30.yaml` | The paper's 30-profile text protocol |
| `configs/evaluation/*.yaml` | Scorer mode, transcript/audio handling, concurrency |
| `configs/models/counselors.yaml` | Model registry and per-model context budgets |
| `configs/protocols/*.yaml` | Multi-session course protocols |

Every host, key, and filesystem path is an environment placeholder. Provider
keys are read at call time and never written into config snapshots, events, or
the HTML report.

## Components

- `src/omnieval/dynamic/` — profiles, provider protocols, session state machine, scorer bridge, artifacts
- `src/omnieval/evaluation/`, `src/omnieval/modalities/` — text and audio scoring
- `src/omnieval/harnesses/` — agent, judge, panel, verifier harnesses
- `src/omnieval/assets/` — versioned standards, prompts, releases
- `src/tiered_bench/` — tiered patient benchmark

## Scope

This is a research evaluation tool. It does not provide diagnosis, treatment, or
crisis services, and its scores are not clinical measurements.
