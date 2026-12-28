# shellcheck shell=bash disable=SC2034  # read by the scripts in this directory
# Diffbot's serving stack for Muse Glimmer 1.5 30B on one DGX Spark
# (diffbot/Muse-Glimmer-1.5-30B, Apache-2.0): Meta's BF16 checkpoint quantized to
# FP8 by vLLM at load, Meta's NVFP4 codes beside it, ~45 plugin files and CUDA
# kernels mounted into the official vLLM image, Diffbot's drafter. Their own
# recipe/dgx-spark/serve.sh runs it; this directory fetches it at a pinned
# revision and starts it the way the other servers here start (port 8888, model
# name muse-glimmer, memory prepared, in the foreground), so ../bench measures it
# beside ../vllm-muse-glimmer. Nothing of Diffbot's is copied into this repository.
# Source it, don't run it. Every value is "${VAR:-default}". The settings of
# theirs that matter here are below; the rest (SPEC_SCHED, G15_*, ...) pass
# through from the environment (their recipe/RELEASE_NOTES.md lists them).

DB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Diffbot's repository: drafter/ and recipe/dgx-spark/ (the RTX PRO 6000 stack is
# not fetched). The same folder ../vllm-muse-glimmer's DRAFTER=diffbot reads.
DIFFBOT_REPO="${DIFFBOT_REPO:-diffbot/Muse-Glimmer-1.5-30B}"
DIFFBOT_REVISION="${DIFFBOT_REVISION:-2be9041faac66e0b8eb0768fc2af0ea63382e639}"
DIFFBOT_DIR="${DIFFBOT_DIR:-/models/$DIFFBOT_REPO}"

# Meta's two checkpoints, each in a folder of its own name under MODELS_DIR (their
# serve.sh's layout; no symlinks, which the container cannot follow): the BF16
# release (~55 GB, loaded and quantized to FP8 at every start) and the NVFP4 one
# (17.4 GB, the same folder and revision ../vllm-muse-glimmer serves).
MODELS_DIR="${MODELS_DIR:-/models/meta-models}"
BF16_REPO="${BF16_REPO:-meta-models/Muse-Glimmer-1.5-30B}"
BF16_REVISION="${BF16_REVISION:-4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa}"
NVFP4_REPO="${NVFP4_REPO:-meta-models/Muse-Glimmer-1.5-30B-NVFP4}"
NVFP4_REVISION="${NVFP4_REVISION:-10be8b0abc62ea899ac715f7d9ad29517b203604}"

# Meta's own drafter, for DRAFTER=meta (the folder ../vllm-muse-glimmer serves;
# ./fetch.sh draft downloads it at this revision).
META_DRAFT_REPO="${META_DRAFT_REPO:-meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant}"
META_DRAFT_REVISION="${META_DRAFT_REVISION:-29586efd3008f8df8f0c6fd573ec283e3cd85e43}"
META_DRAFT_DIR="${META_DRAFT_DIR:-$MODELS_DIR/${META_DRAFT_REPO##*/}}"

# The server, as ../vllm-muse-glimmer: port 8888, model name muse-glimmer, every
# address of this machine (HOST is their BIND; 127.0.0.1 = this machine only).
PORT="${PORT:-8888}"
HOST="${HOST:-0.0.0.0}"
SERVED="${SERVED:-muse-glimmer}"
NAME="${NAME:-gb10-vllm-muse-diffbot}"
# Empty = no key, as on the other servers here; set one when the port is reachable
# from a network you don't trust (clients then send Authorization: Bearer ...).
API_KEY="${API_KEY:-}"

# ---- their settings ----
# Share of the memory for the server. The K/V pool is what the weights leave:
# 0.70 (theirs) holds ~2.3M tokens, i.e. two requests at 1M, or four whose
# contexts add up to ~2.3M. Four full 1M contexts at once need ~0.90, which
# leaves the system ~12 GB: not tried here.
UTIL="${UTIL:-0.70}"
MAX_LEN="${MAX_LEN:-1048576}"   # longest prompt + reply, tokens
MAX_SEQS="${MAX_SEQS:-16}"      # requests at once; their draft trees cover the first 4
# Drafter: diffbot (theirs, 23 drafts a step, draft trees), meta (Meta's,
# 15 drafts) or a folder. NUM_SPEC is 23 or 15 (their verify kernels).
DRAFTER="${DRAFTER:-diffbot}"
case "$DRAFTER" in
  diffbot) DRAFT_DIR="$DIFFBOT_DIR/drafter"; NUM_SPEC="${NUM_SPEC:-23}" ;;
  meta)    DRAFT_DIR="$META_DRAFT_DIR";      NUM_SPEC="${NUM_SPEC:-15}" ;;
  *)       DRAFT_DIR="$DRAFTER";             NUM_SPEC="${NUM_SPEC:-15}" ;;
esac

# Compiled kernels, kept between starts (their default place).
CACHE_DIR="${CACHE_DIR:-$HOME/.cache/muse-glimmer-1.5/dgx-spark}"
# Before the start, with the GPU idle: drop the page cache and compact free memory
# (../scripts/mem-prep.sh). 0 = memory as it is.
MEM_PREP="${MEM_PREP:-1}"
# The start needs UTIL x MemTotal + 6 GiB available (their UTIL, 0.70 on Spark).
MIN_FREE_GIB="${MIN_FREE_GIB:-}"
# 1: leave it running in the background (docker logs -f $NAME; docker rm -f $NAME).
DETACH="${DETACH:-0}"
# The chat template's "Current date: <today>." (Muse Glimmer 1.5's, from the server's clock),
# in the system block at the very start of every prompt: the date turning over at midnight
# changes the first tokens, so the prefix cache of a long conversation is lost and its whole
# prompt filled again. 0: left out (vLLM's --default-chat-template-kwargs current_date ""),
# the prefix stays the same; a client that wants the date sends chat_template_kwargs.current_date
# or writes it in its own system prompt. 1: the template's own date.
TEMPLATE_DATE="${TEMPLATE_DATE:-0}"
# LoRA adapters through vLLM's own LoRA, each served under its own model id (their
# stack does not cover it: serve.sh turns off the pieces that go past it, which
# costs ~22% of the prompt speed for every request, so none by default):
#   LORAS=uncensored            grumd0's abliteration adapter, model "muse-glimmer-uncensored"
#   LORAS=hooks                 our hooks adapter, model "hooks"
#   LORAS=uncensored,hooks      both
#   LORAS=name=/dir,...         any PEFT adapters
# They are copied under CACHE_DIR/loras/ (the one folder of ours their container
# mounts) at every start; the rank cap and slots follow from their adapter_config.json.
LORAS="${LORAS:-}"
# The short names: grumd0's rank-1 OpenUncensored edit of the NVFP4 weights (o_proj +
# down_proj; ./fetch.sh lora, the folder and revision ../vllm-muse-glimmer serves by
# default), and the hooks adapter ../vllm-muse-glimmer/train/sft.sh writes.
UNCENSORED_REPO="${UNCENSORED_REPO:-grumd0/Muse-Glimmer-1.5-30B-NVFP4-OpenUncensored-LoRA}"
UNCENSORED_REVISION="${UNCENSORED_REVISION:-4479d318f7950b5dd4d5233c4840a7b7fd1aef34}"
UNCENSORED_DIR="${UNCENSORED_DIR:-/models/$UNCENSORED_REPO}"
HOOKS_DIR="${HOOKS_DIR:-$HOME/.cache/gb10-train/runs/hooks/adapter}"
