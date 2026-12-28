# shellcheck shell=bash disable=SC2034  # read by the scripts in this directory
# Shared settings for meta-models/Muse-Glimmer-1.5-30B-NVFP4 (Meta's dense 30B,
# QAD NVFP4) with its DFlash-2 drafter on vLLM in Meta's / vLLM's Muse Glimmer
# image, pinned by digest, as the official recipe runs it on DGX Spark
# (vllm-project/vllm recipes/models/meta-models/Muse-Glimmer-1.5-30B.yaml,
# "dgx_spark_gb10: verified"), plus LoRA adapters on top of the unchanged
# official weights. Once a vLLM release carries the model, it belongs in
# ../models/ as a profile.
# Source it, don't run it. Every value is "${VAR:-default}":
#   LORAS=none DRAFT=off ./serve.sh

MG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# The container: the image the recipe names (amd64 and arm64, CUDA 13.0, so it
# runs on driver 580). pull.sh pins the digest it pulled in image.lock;
# IMAGE_DIGEST set in the shell wins.
IMAGE="${IMAGE:-vllm/vllm-openai}"
IMAGE_TAG="${IMAGE_TAG:-muse-glimmer-15}"
if [ -z "${IMAGE_DIGEST:-}" ] && [ -f "$MG_ROOT/image.lock" ]; then
  IMAGE_DIGEST="$(tr -d '[:space:]' < "$MG_ROOT/image.lock")"
fi
IMAGE_DIGEST="${IMAGE_DIGEST:-}"
image_ref() {
  if [ -n "$IMAGE_DIGEST" ]; then echo "$IMAGE@$IMAGE_DIGEST"; else echo "$IMAGE:$IMAGE_TAG"; fi
}
CONTAINER_NAME="${CONTAINER_NAME:-gb10-vllm-muse-glimmer}"
# Before the start, with the GPU idle: drop the page cache and compact free
# memory (../scripts/mem-prep.sh). 0 = memory as it is.
MEM_PREP="${MEM_PREP:-1}"

# The weights, Meta's own, at the revisions this directory was written against
# (fetch.sh downloads all three at these revisions; each is mounted read-only).
MODEL_REPO="${MODEL_REPO:-meta-models/Muse-Glimmer-1.5-30B-NVFP4}"
MODEL_REVISION="${MODEL_REVISION:-10be8b0abc62ea899ac715f7d9ad29517b203604}"
MODEL_DIR="${MODEL_DIR:-/models/$MODEL_REPO}"
DRAFT_REPO="${DRAFT_REPO:-meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant}"
DRAFT_REVISION="${DRAFT_REVISION:-29586efd3008f8df8f0c6fd573ec283e3cd85e43}"
# DRAFTER: meta (the drafter above, block 16) or diffbot: the drafter/ folder of
# diffbot/Muse-Glimmer-1.5-30B (Apache-2.0), Meta's NVFP4 drafter fine-tuned by
# Diffbot for agentic coding with a block of 24 (23 drafts a step; same format,
# Meta's config.json). fetch.sh diffbot downloads that folder only (1.9 GB).
DRAFTER="${DRAFTER:-meta}"
DIFFBOT_REPO="${DIFFBOT_REPO:-diffbot/Muse-Glimmer-1.5-30B}"
DIFFBOT_REVISION="${DIFFBOT_REVISION:-2be9041faac66e0b8eb0768fc2af0ea63382e639}"
DIFFBOT_DIR="${DIFFBOT_DIR:-/models/$DIFFBOT_REPO}"
case "$DRAFTER" in
  diffbot) DRAFT_DIR="${DRAFT_DIR:-$DIFFBOT_DIR/drafter}" ;;
  *) DRAFT_DIR="${DRAFT_DIR:-/models/$DRAFT_REPO}" ;;
esac

# LoRA adapters, each served under its own model id beside the base model:
# a comma-separated list of name=directory (a PEFT adapter: adapter_config.json
# + adapter_model.safetensors), or "none". A request picks one by "model".
# The default is grumd0's rank-1 adapter that applies OpenUncensored's
# abliteration edit to the NVFP4 weights (o_proj + down_proj, 7.5 MB, KLD 0.008
# to the base, AdvBench refusals 6/100 by its card); fetch.sh downloads it at:
LORA_REPO="${LORA_REPO:-grumd0/Muse-Glimmer-1.5-30B-NVFP4-OpenUncensored-LoRA}"
LORA_REVISION="${LORA_REVISION:-4479d318f7950b5dd4d5233c4840a7b7fd1aef34}"
LORA_DIR="${LORA_DIR:-/models/$LORA_REPO}"
LORAS="${LORAS:-muse-glimmer-uncensored=$LORA_DIR}"
# 1: the first LoRA answers to MODEL_NAME (clients that know one name get it)
# and the base model to MODEL_NAME-base.
LORA_AS_MAIN="${LORA_AS_MAIN:-0}"
# Adapter slots on the GPU (at least the number in LORAS) and their rank cap
# (empty: the largest r among LORAS' adapter_config.json, rounded up to what
# vLLM takes: 1, 8, 16, 32, 64, ...).
MAX_LORAS="${MAX_LORAS:-}"
MAX_LORA_RANK="${MAX_LORA_RANK:-}"
# 1: POST /v1/load_lora_adapter and /v1/unload_lora_adapter load and drop
# adapters while the server runs (VLLM_ALLOW_RUNTIME_LORA_UPDATING; raise
# MAX_LORAS for them). They take no API key of their own: bind HOST=127.0.0.1
# or set API_KEY when the port is reachable from elsewhere.
LORA_RUNTIME="${LORA_RUNTIME:-0}"
# Every directory a runtime-loaded adapter may come from (mounted read-only).
LORA_LIBRARY="${LORA_LIBRARY:-}"

# Speculative decoding: dflash (Meta's DFlash-2 drafter, the recipe's default on
# Spark) or off. SPEC_K drafts a step; SPEC_SCHEDULE, vLLM's blog schedule,
# sets the drafts by batch size ([first, last, drafts]: 15 for 1-3 requests,
# 7, 3, then 2 at 32-64), "" for a fixed SPEC_K. The drafter runs without the
# LoRA, so where an adapter changes the answer, fewer drafts are accepted.
# (Adaptive verification, tonyd2wild's recipe's choice, does not go with LoRA
# in vLLM, so it is not offered here.)
DRAFT="${DRAFT:-dflash}"
# Diffbot's drafter: 23 drafts for one request (its block), then the same steps down
# (Diffbot's own schedule is [[1,1,23],[2,16,15]], with its draft-tree kernels).
if [ "$DRAFTER" = diffbot ]; then
  SPEC_K="${SPEC_K:-23}"
  SPEC_SCHEDULE="${SPEC_SCHEDULE-[[1,1,23],[2,3,15],[4,15,7],[16,31,3],[32,64,2]]}"
fi
SPEC_K="${SPEC_K:-15}"
SPEC_SCHEDULE="${SPEC_SCHEDULE-[[1,3,15],[4,15,7],[16,31,3],[32,64,2]]}"
# How the drafter picks its tokens: "" (vLLM's default, greedy: the argmax, taken as
# one-hot by the rejection test), probabilistic (it samples, the full draft logits go
# into the test; more GPU memory), or probabilistic:S (the draft temperature is S x
# the request's). The model's default sampling is temperature 1.0 (generation_config),
# where greedy drafts are rejected more often; grumd0 serves with probabilistic:0.65.
# Not measured here; needs the image to know the fields (a start that does not says so).
DRAFT_SAMPLE="${DRAFT_SAMPLE:-}"

# NVFP4 linear kernels: w4a16 (the vLLM blog's Spark command: Humming for the
# weight-only layers, ~15% faster decode than Marlin), all (Humming for the
# W4A4 MLPs too: tonyd2wild measured -3.0 to -5.5 ms a step on a nightly image,
# not checked on this one), off (vLLM's own choice).
HUMMING="${HUMMING:-w4a16}"

# Memory and limits, the recipe's on Spark. GMU 0.7 leaves the CPU its share of
# the unified memory; the start needs GMU x MemTotal + 6 GiB free (MIN_FREE_GIB
# overrides). KV_DTYPE auto = BF16; fp8 stores the 13 global layers in FP8 and
# keeps the 39 sliding-window ones BF16 (about twice the tokens; the official
# recipe marks 4-bit KV unsupported on Spark, so it is not offered).
GMU="${GMU:-0.7}"
MIN_FREE_GIB="${MIN_FREE_GIB:-}"
KV_DTYPE="${KV_DTYPE:-auto}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-auto}"
MAX_SEQS="${MAX_SEQS:-64}"
MAX_BATCHED="${MAX_BATCHED:-8192}"
# 1: text only (no vision encoder: ~1.2 GB more for the KV cache); NO_VIDEO=1 keeps
# images but refuses video (less memory held for the encoder's video profile).
LANGUAGE_ONLY="${LANGUAGE_ONLY:-0}"
NO_VIDEO="${NO_VIDEO:-0}"
# The target's attention backend (--attention-backend, e.g. FLASHINFER, TRITON_ATTN);
# "" leaves vLLM's choice. tonyd2wild runs TRITON_ATTN, grumd0 FLASHINFER (on SM86).
ATTN_BACKEND="${ATTN_BACKEND:-}"
# Passed through when set (JSON), e.g. tonyd2wild's capture sizes.
COMPILATION_CONFIG="${COMPILATION_CONFIG:-}"

# Training (train/): the NVFP4 weights dequantized to BF16 (train/dequant.sh writes them,
# ~62 GB), the base LoRA adapters are trained against; TRAIN_CACHE holds the venv
# (transformers 5.27.1, peft 0.22.0 on the image's torch), runs and logs.
MODEL_BF16_DIR="${MODEL_BF16_DIR:-/models/gb10/Muse-Glimmer-1.5-30B-NVFP4-as-BF16}"
TRAIN_CACHE="${TRAIN_CACHE:-$HOME/.cache/gb10-train}"

# JIT kernel and compile caches, kept between runs (the container runs as root).
CACHE_DIR="${CACHE_DIR:-$HOME/.cache/gb10-vllm-muse-glimmer}"

# The API: OpenAI-compatible at http://HOST:PORT/v1, 8888 like ../serve.sh, so
# ../bench/ works unchanged; one server at a time (one pool of memory).
MODEL_NAME="${MODEL_NAME:-muse-glimmer}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8888}"
API_KEY="${API_KEY:-}"
# 1: docker run -d --restart unless-stopped (logs: docker logs -f $CONTAINER_NAME;
# stop: docker rm -f $CONTAINER_NAME); 0: in the foreground, Ctrl-C stops it.
DETACH="${DETACH:-0}"
# The chat template's "Current date: <today>." (Muse Glimmer 1.5's, from the server's clock),
# in the system block at the very start of every prompt: the date turning over at midnight
# changes the first tokens, so the prefix cache of a long conversation is lost and its whole
# prompt filled again. 0: left out (vLLM's --default-chat-template-kwargs current_date ""),
# the prefix stays the same; a client that wants the date sends chat_template_kwargs.current_date
# or writes it in its own system prompt. 1: the template's own date.
TEMPLATE_DATE="${TEMPLATE_DATE:-0}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
EXTRA_ENV="${EXTRA_ENV:-}"

need_docker() {
  if ! command -v docker >/dev/null; then
    echo "docker not found (DGX OS ships it; sudo apt install docker.io otherwise)" >&2
    exit 1
  fi
  if ! docker info >/dev/null 2>&1; then
    echo "docker is installed but not usable by $(id -un): sudo usermod -aG docker $(id -un)," \
      "then log in again (or run with sudo)" >&2
    exit 1
  fi
}
