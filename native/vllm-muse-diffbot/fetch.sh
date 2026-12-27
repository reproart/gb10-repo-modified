#!/usr/bin/env bash
# Download what Diffbot's stack runs, each at the revision config.sh pins, with `hf download`:
#
#   ./fetch.sh            all three
#   ./fetch.sh stack      Diffbot's drafter/ and recipe/dgx-spark/ (~2 GB)
#   ./fetch.sh bf16       Meta's BF16 release (~55 GB): their stack quantizes it to FP8 at load
#   ./fetch.sh nvfp4      Meta's NVFP4 release (17.4 GB; ../vllm-muse-glimmer has it already
#                         when MODELS_DIR is the same)
#   ./fetch.sh draft      Meta's drafter, for DRAFTER=meta (not in "all"; the same folder as
#                         ../vllm-muse-glimmer's)
#   ./fetch.sh lora       grumd0's uncensored adapter, for LORAS=uncensored (not in "all";
#                         the same folder as ../vllm-muse-glimmer's)
# HF_TOKEN in the environment if the Hub asks for one.
set -euo pipefail

. "$(dirname "${BASH_SOURCE[0]}")/config.sh"

command -v hf >/dev/null || {
  echo "hf not found: python3 -m venv ~/hf && ~/hf/bin/pip install -U huggingface_hub, then PATH=~/hf/bin:\$PATH" >&2
  exit 1; }
want=("$@")
[ ${#want[@]} -gt 0 ] || want=(stack bf16 nvfp4)
# large downloads: never beside a GPU job (a Spark has hung so)
"$DB_ROOT/../scripts/mem-prep.sh" idle || exit 1
for w in "${want[@]}"; do
  only=()
  case "$w" in
    stack) repo=$DIFFBOT_REPO rev=$DIFFBOT_REVISION dir=$DIFFBOT_DIR
           # the Spark stack and the drafter, with their licence files; not the RTX PRO 6000 stack
           only=(--include "drafter/*" "recipe/dgx-spark/*" "recipe/RELEASE_NOTES.md" README.md LICENSE NOTICE
                 THIRD_PARTY_NOTICES.md) ;;
    bf16)  repo=$BF16_REPO rev=$BF16_REVISION dir=$MODELS_DIR/${BF16_REPO##*/} ;;
    nvfp4) repo=$NVFP4_REPO rev=$NVFP4_REVISION dir=$MODELS_DIR/${NVFP4_REPO##*/} ;;
    draft) repo=$META_DRAFT_REPO rev=$META_DRAFT_REVISION dir=$META_DRAFT_DIR ;;
    lora)  repo=$UNCENSORED_REPO rev=$UNCENSORED_REVISION dir=$UNCENSORED_DIR ;;
    *) echo "what to fetch: stack, bf16, nvfp4, draft or lora, not '$w'" >&2; exit 2 ;;
  esac
  echo "== $repo @ ${rev:0:12} -> $dir =="
  mkdir -p "$dir"
  HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}" hf download "$repo" --revision "$rev" --local-dir "$dir" "${only[@]}"
done
