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

## License and required permission

Omni-PsyBench original material is licensed under [CC BY-NC 4.0](../LICENSE).
**The 20 profiles with IDs starting with `cpsycounr_` and their derived
dialogues are excluded.** Before using these materials, [apply to the
CPsyCounR team](https://huggingface.co/datasets/CAS-SIAT-XinHai/CPsyCounR)
and obtain approval covering your intended use. Follow the upstream terms.
Access to this repository grants no permission to redistribute these materials.

Without approval, skip the full 30-profile evaluation. Select only the
`mom_` profiles, as in the single-profile example below. Treat all profiles
as sensitive, regardless of their source.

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

Treat all simulated profiles, transcripts and traces as sensitive because some
profiles draw on clinical materials. Limit access to authorized researchers,
use protected storage, and keep raw content out of public logs. Check retention
and data-use terms before sending content to a model service. Do not attempt
re-identification or add real patient records. Share aggregate results and
remove working copies when the evaluation is complete.
