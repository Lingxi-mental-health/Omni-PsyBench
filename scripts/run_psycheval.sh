#!/usr/bin/env bash
# Score a finished PsychEval conversation run with the 22-dimension judge.
#
# Usage: scripts/run_psycheval.sh <runner-output-dir>
#
# <runner-output-dir> is a directory of per-session transcripts produced by an
# external runner (or by data_synthesis/omni_bridge). Set OPENROUTER_API_KEY or
# the provider key named in the runtime config.
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "usage: $0 <runner-output-dir>" >&2
  exit 2
fi

INPUT_DIR="$1"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "${REPO_ROOT}/benchmarks/psycheval"

python -m src.eval \
  --config configs/runtime/eval_default.yaml \
  --input "${INPUT_DIR}"

echo "results written under: $(pwd)/data/eval_outputs"
