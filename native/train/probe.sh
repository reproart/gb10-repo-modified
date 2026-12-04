#!/usr/bin/env bash
# The LoRA training probe for Qwen4-35B-A3B (qwen4_lora_probe.py), through
# run.sh (the serving image plus a venv; see there).
#
#   ./probe.sh                                   FP8 checkpoint, 512 / 2048 / 4096 tokens
#   ./probe.sh --dequantize                      experts as BF16 (does not fit next to the n-gram table)
#   ./probe.sh --logprobs-only --tag NAME        base logprobs only
#   ./probe.sh --lengths 1024 --steps 8          any qwen4_lora_probe.py flag
# then, with the server up (../sglang-qwen4/serve.sh, any STRATEGY):
#   python3 qwen4_lora_probe.py compare
#
# Output (probe-<time>.log, probe.log -> the latest, base-logprobs*.json,
# adapter/) goes to TRAIN_CACHE/probe-out.
set -euo pipefail
TRAIN_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$TRAIN_ROOT/../sglang-qwen4/config.sh"
TRAIN_CACHE="${TRAIN_CACHE:-$HOME/.cache/gb10-train}"
PROBE_OUT="${PROBE_OUT:-$TRAIN_CACHE/probe-out}"
mkdir -p "$PROBE_OUT"
export TRAIN_CACHE LOG_DIR="$PROBE_OUT" LOG_NAME=probe
exec "$TRAIN_ROOT/run.sh" qwen4_lora_probe.py probe --model "$MODEL_DIR" --out "$PROBE_OUT" "$@"
