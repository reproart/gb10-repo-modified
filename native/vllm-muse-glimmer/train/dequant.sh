#!/usr/bin/env bash
# Once, after ../fetch.sh model: Meta's NVFP4 weights dequantized to BF16 into
# MODEL_BF16_DIR (~62 GB; lora/dequant_base.py in the image), the base that LoRA
# adapters are trained against (probe.sh, and training after it).
#   ./dequant.sh
set -euo pipefail
LANE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$LANE/config.sh"
[ -f "$MODEL_DIR/config.json" ] || { echo "no checkpoint at $MODEL_DIR: $LANE/fetch.sh model" >&2; exit 1; }
if [ -d "$MODEL_BF16_DIR" ] && [ -n "$(ls -A "$MODEL_BF16_DIR")" ]; then
  echo "$MODEL_BF16_DIR is there already (rm -r it to make it again)" >&2; exit 1
fi
parent="$(dirname "$MODEL_BF16_DIR")"
mkdir -p "$MODEL_BF16_DIR"
free_gb=$(df -BG --output=avail "$parent" | tail -1 | tr -dc 0-9)
MIN_FREE_GB="${MIN_FREE_GB:-70}"   # (both overridable for test-train.sh)
[ "$free_gb" -ge "$MIN_FREE_GB" ] || { echo "$parent has $free_gb GB free; the BF16 copy needs ~62 GB" >&2; exit 1; }
# a 62 GB write: never beside a GPU job (a Spark has hung so)
[ "${IDLE_CHECK:-1}" = 0 ] || "$LANE/../scripts/mem-prep.sh" idle || exit 1
MOUNTS="$MODEL_BF16_DIR${MOUNTS:+ $MOUNTS}" NOVENV=1 LOG_NAME=dequant \
  exec "$LANE/train/run.sh" lora/dequant_base.py --src "$MODEL_DIR" --out "$MODEL_BF16_DIR" "$@"
