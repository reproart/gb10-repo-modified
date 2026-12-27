# shellcheck shell=bash disable=SC2034  # read by the scripts in this directory
# Diffbot's serving stack for Muse Glimmer 1.5 30B on one DGX Spark
# (diffbot/Muse-Glimmer-1.5-30B, Apache-2.0): Meta's BF16 checkpoint quantized to
# FP8 by vLLM at load, Meta's NVFP4 codes beside it, ~45 plugin files and CUDA
# kernels mounted into the official vLLM image, Diffbot's drafter. Their own
# recipe/dgx-spark/serve.sh runs it; this directory fetches it at a pinned
# revision and starts it the way the other servers here start (port 8888, model
# name muse-glimmer, memory prepared, in the foreground), so ../bench measures it
# beside ../vllm-muse-glimmer. Nothing of Diffbot's is copied into this repository.
# Source it, don't run it. Every value is "${VAR:-default}"; Diffbot's own
# settings (UTIL, MAX_LEN, MAX_SEQS, NUM_SPEC, SPEC_SCHED, G15_*, ...) pass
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

# The server, as the other directories here: port 8888, model name muse-glimmer.
# HOST is their BIND (127.0.0.1 by default: 0.0.0.0 opens it to every network).
PORT="${PORT:-8888}"
HOST="${HOST:-127.0.0.1}"
SERVED="${SERVED:-muse-glimmer}"
NAME="${NAME:-gb10-vllm-muse-diffbot}"
# Their server always wants a key. Without API_KEY one is made once and kept in
# KEY_FILE (mode 600); serve.sh prints the line that gives it to ../bench.
KEY_FILE="${KEY_FILE:-$HOME/.config/gb10/muse-diffbot.key}"
# Compiled kernels, kept between starts (their default place).
CACHE_DIR="${CACHE_DIR:-$HOME/.cache/muse-glimmer-1.5/dgx-spark}"
# Before the start, with the GPU idle: drop the page cache and compact free memory
# (../scripts/mem-prep.sh). 0 = memory as it is.
MEM_PREP="${MEM_PREP:-1}"
# The start needs UTIL x MemTotal + 6 GiB available (their UTIL, 0.70 on Spark).
MIN_FREE_GIB="${MIN_FREE_GIB:-}"
# 1: leave it running in the background (docker logs -f $NAME; docker rm -f $NAME).
DETACH="${DETACH:-0}"
# LoRA adapters through vLLM's own LoRA (an experiment: Diffbot's stack does not say
# whether its fused kernels go through it), each served under its own model id:
# name=directory,... of PEFT adapters, or empty. They are copied under
# CACHE_DIR/loras/ (the one folder of ours their container mounts) at every start.
# The rank cap and slots follow from the adapters' adapter_config.json.
LORAS="${LORAS:-}"
