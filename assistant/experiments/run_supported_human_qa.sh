#!/usr/bin/env bash
set -euo pipefail

# Execute the preregistered supported-human QA study after both author packets
# have been finalized. Existing prediction files are resumed by the evaluators.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

BENCHMARK="data/benchmark/supported/supported.test.jsonl"
MANIFEST="data/benchmark/supported/supported.manifest.json"
PROTOCOL="experiments/supported-human-qa-protocol.json"
ANALYSIS_CONFIG="experiments/supported-human-qa-final-analysis.json"
ENDPOINT="${ENDPOINT:-http://127.0.0.1:8765/v1/chat/completions}"
MODEL="${MODEL:-}"
DRY_RUN="${DRY_RUN:-0}"

run() {
  printf '\n+ '
  printf '%q ' "$@"
  printf '\n'
  if [[ "$DRY_RUN" != "1" ]]; then
    "$@"
  fi
}

require_file() {
  if [[ ! -f "$1" ]]; then
    printf 'Required file is missing: %s\n' "$1" >&2
    exit 1
  fi
}

require_file "$PROTOCOL"
require_file "$ANALYSIS_CONFIG"
if [[ "$DRY_RUN" != "1" ]]; then
  require_file "$BENCHMARK"
  require_file "$MANIFEST"
  if [[ -z "$MODEL" ]]; then
    printf 'Set MODEL to the exact model name exposed by the vLLM server.\n' >&2
    exit 1
  fi
else
  MODEL="${MODEL:-Qwen/Qwen3-8B}"
fi

COMMON_LLM=(
  --endpoint "$ENDPOINT"
  --model "$MODEL"
  --temperature 0
  --seed 42
  --max-tokens 1024
  --workers 4
  --no-thinking
)

run uv run python main.py benchmark-supported-protocol-verify \
  --protocol "$PROTOCOL"

run uv run python main.py benchmark-validate \
  --input "$BENCHMARK" \
  --manifest "$MANIFEST" \
  --output data/benchmark/supported/supported.validation.json

run uv run python main.py kg-query-evaluate \
  --input "$BENCHMARK" \
  --output data/runs/supported-human/kg-query/test.predictions.jsonl \
  --summary data/runs/supported-human/kg-query/test.summary.json

run uv run python main.py llm-only-evaluate \
  --input "$BENCHMARK" \
  --output data/runs/supported-human/llm-only/test.predictions.jsonl \
  --summary data/runs/supported-human/llm-only/test.summary.json \
  "${COMMON_LLM[@]}"

run uv run python main.py semantic-llm-evaluate \
  --input "$BENCHMARK" \
  --output data/runs/supported-human/semantic-llm/test.predictions.jsonl \
  --summary data/runs/supported-human/semantic-llm/test.summary.json \
  --top-k 10 \
  --embedding-device cpu \
  "${COMMON_LLM[@]}"

run uv run python main.py hybrid-kag-evaluate \
  --input "$BENCHMARK" \
  --output data/runs/supported-human/hybrid-kag/test.predictions.jsonl \
  --summary data/runs/supported-human/hybrid-kag/test.summary.json \
  --top-k 10 \
  --max-graph-evidence 12 \
  --embedding-device cpu \
  --ablation none \
  "${COMMON_LLM[@]}"

for ablation in no-semantic no-evidence no-provenance; do
  run uv run python main.py hybrid-kag-evaluate \
    --input "$BENCHMARK" \
    --output "data/runs/supported-human/hybrid-kag/ablations/${ablation}.test.predictions.jsonl" \
    --summary "data/runs/supported-human/hybrid-kag/ablations/${ablation}.test.summary.json" \
    --top-k 10 \
    --max-graph-evidence 12 \
    --embedding-device cpu \
    --ablation "$ablation" \
    "${COMMON_LLM[@]}"
done

run uv run python main.py qa-results-analyze \
  --config "$ANALYSIS_CONFIG" \
  --output-dir data/analysis/supported-human-test \
  --bootstrap-samples 10000 \
  --seed 42

printf '\nSupported-human QA study completed.\n'
