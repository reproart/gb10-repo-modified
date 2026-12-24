#!/usr/bin/env bash
# The LoRA training probe for Muse Glimmer 1.5 (muse_lora_probe.py) on the NVFP4
# weights dequantized to BF16 (dequant.sh), through run.sh (the serving image plus
# a venv with transformers 5.27.1 and peft 0.22.0).
#
#   ./probe.sh                                   fake-quantized MLP inputs, 512 / 2048 / 4096 tokens
#   ./probe.sh --logprobs-only --no-fakequant    the BF16-input dump too, for the comparison
#   ./probe.sh --lengths 1024 --steps 8          any muse_lora_probe.py flag
# then, with the server up (LORAS=none ../serve.sh), on the host:
#   python3 muse_lora_probe.py compare --logprobs ~/.cache/gb10-train/muse-probe-out/base-logprobs-fq.json
#   python3 muse_lora_probe.py compare --logprobs ~/.cache/gb10-train/muse-probe-out/base-logprobs-nofq.json
#
# Output (base-logprobs-*.json, adapter/) goes to TRAIN_CACHE/muse-probe-out; the log
# to TRAIN_CACHE/logs/muse-probe.log.
set -euo pipefail
LANE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$LANE/config.sh"
[ -f "$MODEL_BF16_DIR/config.json" ] || { echo "no BF16 base at $MODEL_BF16_DIR: $LANE/train/dequant.sh" >&2; exit 1; }
OUT="${OUT:-$TRAIN_CACHE/muse-probe-out}"
mkdir -p "$OUT"
LOG_NAME=muse-probe exec "$LANE/train/run.sh" train/muse_lora_probe.py probe --model "$MODEL_BF16_DIR" --out "$OUT" "$@"
