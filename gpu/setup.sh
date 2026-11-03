#!/usr/bin/env bash
# Setup for the `study` stage (gpu/vastai.toml): runs as root inside vllm/vllm-openai:v0.33.0,
# which on vast.ai *is* the instance (no Docker inside it). Installs the project with uv,
# fetches and indexes the corpus, and starts vLLM on 127.0.0.1:8000 in the background.
# Safe to re-run. Then: bash gpu/run_study.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PATH="$HOME/.local/bin:$PATH"
: "${SERVED_MODEL:?set SERVED_MODEL (gpu/vastai.toml)}"
: "${TOOL_CALL_PARSER:?set TOOL_CALL_PARSER (gpu/vastai.toml)}"

step() { echo; echo "== $1"; }

step "GPU"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv

step "uv and the project"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/0.13.6/install.sh | sh
uv sync --frozen --no-dev

step "Corpus (polite fetch from data/sources.yaml) and indexes"
uv run dra corpus fetch
uv run dra index build

step "vLLM serving $SERVED_MODEL"
mkdir -p results/gpu
if ! curl -sf http://127.0.0.1:8000/v1/models >/dev/null; then
  nohup vllm serve "$SERVED_MODEL" --host 127.0.0.1 --port 8000 \
    --enable-auto-tool-choice --tool-call-parser "$TOOL_CALL_PARSER" \
    --max-model-len 32768 > results/gpu/vllm.log 2>&1 &
fi
for _ in $(seq 1 120); do
  curl -sf http://127.0.0.1:8000/v1/models >/dev/null && break
  sleep 10
done
curl -sf http://127.0.0.1:8000/v1/models || { tail -n 50 results/gpu/vllm.log; exit 1; }
