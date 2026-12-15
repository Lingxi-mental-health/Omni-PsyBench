# Omni-PsyBench evaluation profiles

30 simulated clients used for the Omni-PsyBench text and audio tracks. They are
evaluation-only: none of these profiles was used to synthesize training data,
and none shares an identifier with the 70 profiles whose synthesized courses
entered SFT.

## Composition

| Source | Count | Notes |
|---|---|---|
| Profile library (working mothers in China) | 10 | Sampled from a 760-profile seed library (215 easy / 309 medium / 236 hard) |
| CPsyCounR mild cognitive-behavioral cases | 20 | Drawn from the 55 mild cases, excluding the 20 reserved elsewhere |
| **Total** | **30** | 10 easy / 15 medium / 5 hard |

The 20 CPsyCounR-derived clients are included with the evaluation protocol only;
check that source's own license before redistributing them. One of the 30 is a
near-duplicate of an SFT training case (same source report, client's name and
location changed); the paper reports the sensitivity analysis that excludes it.

## Files

| Path | Content |
|---|---|
| `profiles_zl30.json` | The original corpus: one JSON object with a `personas` list of all 30 profiles. Verify this file using `published_corpus_sha256` in `manifest.json`. The older `source_corpus_sha256` is retained for provenance and differs from the published bytes. |
| `profiles/profiles_<id>.json` | One file per profile, wrapped in the same `personas`-list envelope so the loader can read either form. |
| `manifest.json` | `profile_id`, selector (`mom/<id>`), file name, difficulty, topic, age, and occupation for each profile, plus the corpus hash and difficulty counts. |

Both layouts work with the Omni-PsyBench loader, which globs
`profiles_*.json` under `--profiles-root` and indexes every `personas[]` entry by
`profile_id`.

## Schema

Each persona carries:

- identity and demographics: `profile_id`, `name`, `age`, `age_numeric`, `gender`, `occupation`, `education`, `family_status`, `children`
- clinical context: `medical_history`, `main_problem`, `topic`
- formulation: `core_beliefs`, `growth_experiences`, `cognitive_chains[]` (`event`, `conditional_assumptions`, `compensatory_strategies`, `automatic_thoughts`, `cognitive_pattern`)
- `language_features` — how the client actually speaks
- `difficulty` — `easy` / `medium` / `hard`, which the runner uses to set resistance

All profile and dialogue content is Chinese. Client names are synthetic.

## Usage

From the repository root, after configuring the model services, run the full protocol with
`bash scripts/run_omni_psybench.sh`. To select one profile, run the following commands.

```bash
cd benchmarks/omni_psybench
python -m omnieval.dynamic --config configs/dynamic/dynamic_omni_psybench30.yaml \
  --counselor-model "$COUNSELOR_MODEL" --profile mom/mom_5_1_2_06 --run-dir ../../runs/single
```

## Privacy

The profiles are synthetic seeds, not real patient records. No real name,
contact detail, or identifier from any clinical dataset appears in them. Do not
add real cases to this directory.
