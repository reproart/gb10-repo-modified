# shellcheck shell=bash disable=SC2034  # read by the scripts in this directory
# sojufx's recipe for Mistral 5 Nano Preview (NemoChonk 95B-A7B) on one DGX Spark
# (github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark, Apache-2.0): his NVFP4
# checkpoint (experts repacked to NVFP4, the BF16 trunk quantized to NVFP4 at load),
# Mistral's vLLM fork with his sm_121 patches, his sparse 4-bit expert kernel for
# decode, an FP8 head with a 2-bit screen, MTP depth 1 on a 32K-vocab drafter head,
# adaptive top-k experts; 4 requests at once, 1M context. Beside ../vllm-nemochonk
# (tonyd2wild's recipe on Mistral's own checkpoint).
# The recipe is not copied here: fetch.sh clones it at RECIPE_COMMIT and runs its
# build.sh; serve.sh runs its start.sh with a stand-in for docker that records the
# server's `docker run`, then starts it the way the other servers here start (port
# 8888, every address, model "nemochonk-nano", no key, in the foreground).
# Source it, don't run it. Every value is "${VAR:-default}".

NS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# The recipe, pinned (2026-12-26, "Use a faster expert router for written tokens").
RECIPE_URL="${RECIPE_URL:-https://github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark.git}"
RECIPE_COMMIT="${RECIPE_COMMIT:-6da1891c8f8c5363a510f04f4d7a016e88eb3832}"
WORK_DIR="${WORK_DIR:-$HOME/.cache/gb10-vllm-nemochonk-sojufx}"
RECIPE_DIR="${RECIPE_DIR:-$WORK_DIR/recipe}"
# His STATE_DIR: the 2-bit head screen (~250 MB, built at the first start, about a
# minute) and FlashInfer's autotune results, kept between starts.
RECIPE_STATE="${RECIPE_STATE:-$WORK_DIR/state}"

# The image his build.sh makes (~50 GB, 20-30 min): lmsysorg/sglang arm64 by digest,
# torch 2.14.0+cu132, the vLLM wheel Mistral's card pins, the fork at his pinned
# commit with his diffs, FlashInfer patched and built for sm_121a, his kernels.
# Tagged by the recipe commit, so a new pin builds a new image.
IMAGE="${IMAGE:-gb10-nemochonk-sojufx:${RECIPE_COMMIT:0:8}}"

# His checkpoint (66.3 GB; Mistral 5 Ecosystem Open-Weight License, as the original:
# Model-as-a-Service and companies above USD 1B revenue need Mistral's licence).
MODEL_REPO="${MODEL_REPO:-sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4}"
MODEL_REVISION="${MODEL_REVISION:-7978c891eb53152bd3b0c45b94b46752d81ba2b2}"
MODEL_DIR="${MODEL_DIR:-/models/$MODEL_REPO}"

# The server, as ../vllm-nemochonk: port 8888, model "nemochonk-nano", every address
# of this machine (127.0.0.1 = this machine only). His start.sh publishes
# 127.0.0.1:8000 and serves "nemochonk"; serve.sh changes both in his command.
PORT="${PORT:-8888}"
HOST="${HOST:-0.0.0.0}"
SERVED="${SERVED:-nemochonk-nano}"
NAME="${NAME:-gb10-vllm-nemochonk-sojufx}"
# Empty = no key, as on the other servers here; set one when the port is reachable
# from a network you don't trust (passed to vLLM as --api-key).
API_KEY="${API_KEY:-}"
# More `vllm serve` flags, after his (unmeasured by him).
EXTRA_ARGS="${EXTRA_ARGS:-}"

# ---- his settings (start.sh), passed through from the shell; his defaults ----
#   MEMORY=0.83     vLLM --gpu-memory-utilization; leaves ~13 GB (the KV pool ~6.3M tokens)
#   SEQS=4          requests at once: his expert kernel covers decode steps of 1-8 tokens
#   CONTEXT=1048576
#   TRUNK=nvfp4     mixed (ten blocks FP8: KL 0.071 against 0.089, 7-9% slower) | fp8 (0.029)
#   TOPK=adaptive   6-10 experts a token; full = always 10 (the model's own routing)
#   MTP=1           draft tokens a step; 0 = off
#   SPARSE_EXPERTS=1 OVERLAP=1 KEEP_ROWS=14 FP8_HEAD=1 Q2_HEAD=1 B12X=1 DRAFT_VOCAB=1
#   DRAFT_SAMPLING=probabilistic AUTOTUNE=1 GDP_FAST=1 PREFILL_CHUNK=8192
MEMORY="${MEMORY:-0.83}"

# ---- ours ----
# Before the start, with the GPU idle: drop the page cache and compact free memory
# (../scripts/mem-prep.sh). 0 = memory as it is.
MEM_PREP="${MEM_PREP:-1}"
# The start needs MEMORY x MemTotal + 4 GiB available; empty = that.
MIN_FREE_GIB="${MIN_FREE_GIB:-}"
# 0: in the foreground, Ctrl-C stops it, not restarted after a reboot (his
# --restart unless-stopped dropped, so it never starts beside another server);
# 1: in the background with his restart policy (docker logs -f $NAME; docker rm -f $NAME).
DETACH="${DETACH:-0}"
# fetch.sh refuses with less free disk (GB): weights 66.3, image ~50 + its build.
MIN_DISK_WEIGHTS="${MIN_DISK_WEIGHTS:-70}"
MIN_DISK_IMAGE="${MIN_DISK_IMAGE:-60}"

recipe_ok() {   # his checkout at the pinned commit, its tracked files unchanged
  [ -d "$RECIPE_DIR/.git" ] &&
    [ "$(git -C "$RECIPE_DIR" rev-parse HEAD 2>/dev/null)" = "$RECIPE_COMMIT" ] &&
    [ -z "$(git -C "$RECIPE_DIR" status --porcelain 2>/dev/null)" ]
}
