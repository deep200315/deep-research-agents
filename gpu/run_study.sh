#!/usr/bin/env bash
# The one GPU command: the study against the local vLLM server, capped by DRA_HARD_LIMIT.
# Results land in results/gpu/study/<run_id>/ and come back to the Mac with the stage results;
# load them there with `uv run dra study import results/gpu/study/<run_id>`.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PATH="$HOME/.local/bin:$PATH"
: "${SERVED_MODEL:?set SERVED_MODEL (gpu/vastai.toml)}"

if [ "${DRA_HARD_LIMIT:-0}" -le 0 ]; then
  echo "ERROR: DRA_HARD_LIMIT is 0. Set the call count the owner agreed in gpu/vastai.toml." >&2
  exit 1
fi

export DRA_LLM_PROVIDER=openai
export DRA_LLM_BASE_URL=http://127.0.0.1:8000/v1
export DRA_LLM_MODEL="$SERVED_MODEL"
export DRA_RESULTS_DIR="$ROOT/results/gpu"

uv run dra study run --name "${STUDY_NAME:-gpu}" --limit "${STUDY_LIMIT:-10}"
uv run dra budget
# The ledger is the record of real calls spent; it comes back with the results.
cp data/llm_ledger.json results/gpu/llm_ledger.json
