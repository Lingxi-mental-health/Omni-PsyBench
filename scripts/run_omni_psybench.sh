#!/usr/bin/env bash
# Run the Omni-PsyBench text track over the 30 evaluation profiles.
#
# Required environment:
#   COUNSELOR_MODEL      model under test, either "vendor/model" or "model@host:port"
#   VISITOR_BASE_URL     OpenAI-compatible simulated-client endpoint (default below)
#   Set provider credentials for the supervisor and judges in the selected protocol.
#   OUTPUT_ROOT          where the run directory is written
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${COUNSELOR_MODEL:?set COUNSELOR_MODEL to the model under test}"
: "${OUTPUT_ROOT:=${REPO_ROOT}/runs}"
: "${VISITOR_BASE_URL:=http://127.0.0.1:30011/v1}"

cd "${REPO_ROOT}/benchmarks/omni_psybench"

python -m omnieval.dynamic \
  --config configs/dynamic/dynamic_omni_psybench30.yaml \
  --profiles-root "${REPO_ROOT}/profiles/profiles" \
  --counselor-model "${COUNSELOR_MODEL}" \
  --set visitor.base_url="${VISITOR_BASE_URL}" \
  --run-dir "${OUTPUT_ROOT}/omni_psybench"

echo "report: ${OUTPUT_ROOT}/omni_psybench/report.html"
