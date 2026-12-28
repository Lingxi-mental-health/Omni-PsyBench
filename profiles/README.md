# Omni-PsyBench evaluation profiles

Request access to the [evaluation profiles](https://huggingface.co/datasets/Lyncia/omni-psybench-dataset) and wait for manual approval. Run these commands from the repository root with your approved account and a read token. The [download script](../scripts/download_profiles.py) lists all 30 IDs and checks the profile count, IDs and order before restoring the local inputs.

```bash
python -m pip install 'huggingface_hub==0.33.0'
huggingface-cli login
python scripts/download_profiles.py
```

Original project material is licensed under [CC BY-NC 4.0](../LICENSE). CPsyCounR-derived material is excluded. Apply to [CPsyCounR](https://huggingface.co/datasets/CAS-SIAT-XinHai/CPsyCounR) for the original cases. Follow the dataset card's third-party terms. Keep profiles and transcripts private.

## Local files

The 30 evaluation profiles comprise 10 working mothers and 20 CPsyCounR-derived simulated clients. The 400 training, 86 validation and 30 test profiles share no source IDs. The script reads only the benchmark and manifest groups of [profiles_test.json](https://huggingface.co/datasets/Lyncia/omni-psybench-dataset/blob/main/profiles_test.json). It recreates `profiles/manifest.json`, `profiles/profiles_zl30.json` and 30 individual files in `profiles/profiles/` from the repository root. Rerunning replaces these generated files.

For an approved local copy, run `python scripts/download_profiles.py --file /path/to/profiles_test.json`. Keep the downloaded file outside Git. To run the full evaluation use `bash scripts/run_omni_psybench.sh`. The offline smoke test uses its own fixture.
