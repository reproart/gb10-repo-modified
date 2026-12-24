#!/usr/bin/env bash
# LoRA SFT for Muse Glimmer 1.5: ../../train/sft.py on the NVFP4 weights dequantized to BF16
# (dequant.sh), the MLP inputs fake-quantized as vLLM rounds them, through run.sh (the
# serving image plus transformers 5.27.1 / peft 0.22.0). The box to itself: no server.
#
#   ./train/sft.sh --data ../train/hooks/data/hooks-train-muse-glimmer.jsonl --name hooks --seq-len 8192 --dry-run
#   ./train/sft.sh --data ../train/hooks/data/hooks-train-muse-glimmer.jsonl --name hooks --seq-len 8192
#   LORAS="hooks=$HOME/.cache/gb10-train/runs/hooks/adapter" ./serve.sh
#
# Any sft.py flag (--eval, --tokens, --rank, --fork, --resume, --no-fakequant, ...). Paths are
# relative to where you run it; data outside this repository and TRAIN_CACHE needs MOUNTS.
# Out: TRAIN_CACHE/runs/NAME (adapter/, fork/, last/, log.jsonl, run.json); the log in
# TRAIN_CACHE/logs/sft.log.
set -euo pipefail
LANE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$LANE/config.sh"
[ -f "$MODEL_BF16_DIR/config.json" ] || { echo "no BF16 base at $MODEL_BF16_DIR: $LANE/train/dequant.sh" >&2; exit 1; }
LOG_NAME="${LOG_NAME:-sft}" exec "$LANE/train/run.sh" ../train/sft.py --model "$MODEL_BF16_DIR" "$@"
