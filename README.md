<div align="center">

<h1>
  🧠 Omni-PsyBench
</h1>

<p><strong>Benchmarking Counseling Competence of Text and Speech Language Models over Multi-Session Counseling</strong></p>

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11+-0084FF?style=flat-square&logo=python&logoColor=white" />
  <img alt="OpenAI-Compatible" src="https://img.shields.io/badge/OpenAI-Compatible-412991?style=flat-square&logo=openai&logoColor=white" />
  <a href="https://github.com/Lingxi-mental-health/Omni-PsyBench"><img alt="GitHub repository" src="https://img.shields.io/badge/GitHub-Omni--PsyBench-181717?style=flat-square&amp;logo=github" /></a>
  <a href="https://huggingface.co/datasets/Lyncia/omni-psybench-dataset"><img alt="Hugging Face dataset" src="https://img.shields.io/badge/Hugging%20Face-Dataset-FFD21E?style=flat-square&amp;logo=huggingface" /></a>
  <a href="https://arxiv.org/abs/2612.28948v1"><img alt="arXiv 2612.28948v1" src="https://img.shields.io/badge/arXiv-2612.28948v1-B31B1B?style=flat-square&amp;logo=arxiv" /></a>
</p>

<p>
  <a href="README.md">English</a> | <a href="README_zh.md">简体中文</a>
</p>

</div>

---

Omni-PsyBench evaluates counseling across sessions using 30 simulated client profiles. The repository also includes the independent PsychEval scorer.


## Installation and offline test

Use Python 3.11 or later from the repository root. The offline test uses a synthetic fixture and requires no keys.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e './benchmarks/omni_psybench[live,course,dotenv]'
(cd benchmarks/omni_psybench && python -m omnieval.dynamic --config configs/dynamic/dynamic_smoke.yaml --run-dir ../../runs/dynamic_smoke)
```

Open `runs/dynamic_smoke/report.html` to check the pipeline. For live runs, export `COUNSELOR_MODEL`, the visitor endpoint and provider keys using [.env.example](.env.example). Review the supervisor and judge settings in the [protocol](benchmarks/omni_psybench/configs/dynamic/dynamic_omni_psybench30.yaml). Live calls may incur charges.

## Evaluation

### Omni-PsyBench

Request access to the [evaluation profiles](https://huggingface.co/datasets/Lyncia/omni-psybench-dataset) and wait for manual approval. Run these commands from the repository root with your approved account and a read token. The [download script](scripts/download_profiles.py) lists all 30 IDs and checks the profile count, IDs and order before restoring the local inputs.

```bash
python -m pip install 'huggingface_hub==0.33.0'
huggingface-cli login
python scripts/download_profiles.py
```

Original project material is licensed under [CC BY-NC 4.0](LICENSE). CPsyCounR-derived material is excluded. Apply to [CPsyCounR](https://huggingface.co/datasets/CAS-SIAT-XinHai/CPsyCounR) for the original cases. Follow the dataset card's third-party terms. Keep profiles and transcripts private.

```bash
bash scripts/run_omni_psybench.sh
```

Each of the 30 simulated clients receives a course of up to 12 sessions with at most 45
turns. A supervisor decides transitions and writes post-session summaries; the counselor
sees summaries, never prior transcripts.

| Phase | Metrics |
|---|---|
| S1 — conceptualization | WAI, TES, CCC-RS, goal formulation |
| S2 — intervention | WAI, TES, CTRS |
| S3 — consolidation | WAI, TES, goal attainment |

`Overall` is the unweighted mean of S1–S3 on a 0–10 scale. CCC-RS, goal formulation, goal
attainment, CCS-R, crisis handling, closure success, and client-side metrics are reported
in separate columns and excluded from `Overall`.

### PsychEval

```bash
bash scripts/run_psycheval.sh "/absolute/path/to/runner-output"
```

Up to 20 sessions of at most 45 turns, model-generated inter-session summaries, skill
retrieval enabled, Gemini-3-Flash as the judge. The 100 evaluation profiles are the first 20
by identifier from each of five schools. The pre-registered primary metric is the mean of
the two client-side columns under error-corrected scoring.

---

[Omni-PsyBench](benchmarks/omni_psybench/README.md) · [Profiles](profiles/README.md) · [PsychEval](benchmarks/psycheval/README.md)

## 📚 Citation

[Omni-PsyBench: Benchmarking Counseling Competence of Text and Speech Language Models over Multi-Session Counseling](https://arxiv.org/abs/2612.28948v1)

```bibtex
@misc{xu2026omnipsybench,
  title         = {{Omni-PsyBench}: Benchmarking Counseling Competence of Text and Speech Language Models over Multi-Session Counseling},
  author        = {Shihao Xu and Mingcong Zuo and Xinying Zhang and Zhenlin Zhang and
                   Jiani Cheng and Wenbo Wang and Weiling Chen and Yuqi Zhang and
                   Yuting Yan and Jingwen Jin and Haiyang Geng and Dongjie Tao and Minghao Wang},
  year          = {2026},
  eprint        = {2612.28948v1},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.28948v1}
}
```
