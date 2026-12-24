#!/usr/bin/env bash
# Download Meta's NVFP4 weights, their DFlash-2 drafter and the default LoRA, each
# at the revision config.sh pins (19.3 GB + 7.5 MB), with `hf download`.
#
#   ./fetch.sh               all three
#   ./fetch.sh lora          the adapter only (also: model, draft)
# HF_TOKEN in the environment if the Hub asks for one.
set -euo pipefail

. "$(dirname "${BASH_SOURCE[0]}")/config.sh"

command -v hf >/dev/null || {
  echo "hf not found: python3 -m venv ~/hf && ~/hf/bin/pip install -U huggingface_hub, then PATH=~/hf/bin:\$PATH" >&2
  exit 1; }
want=("$@")
[ ${#want[@]} -gt 0 ] || want=(model draft lora)
# a 17 GB download: never beside a GPU job (a Spark has hung so); the adapter alone is small
if [ "${want[*]}" != lora ]; then "$MG_ROOT/../scripts/mem-prep.sh" idle || exit 1; fi
for w in "${want[@]}"; do
  case "$w" in
    model) repo=$MODEL_REPO rev=$MODEL_REVISION dir=$MODEL_DIR ;;
    draft) repo=$DRAFT_REPO rev=$DRAFT_REVISION dir=$DRAFT_DIR ;;
    lora)  repo=$LORA_REPO  rev=$LORA_REVISION  dir=$LORA_DIR ;;
    *) echo "what to fetch: model, draft or lora, not '$w'" >&2; exit 2 ;;
  esac
  echo "== $repo @ ${rev:0:12} -> $dir =="
  mkdir -p "$dir"
  HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}" hf download "$repo" --revision "$rev" --local-dir "$dir"
done
