# shellcheck shell=bash disable=SC2034  # read by the scripts in this directory
# Shared settings for ai-sage/GigaChat4-37B-A4B on SGLang in LMSYS's nightly
# container. GigaChat 4 is in SGLang main since 2026-11-26 (#50613), not in a
# release (1.0.0, 2026-12-01, has GigaChat 3.5 only), and the nightly wheels are
# x86_64 only; LMSYS's nightly images are multi-arch, so this directory runs one,
# pinned by digest, the way ../sglang-inkling/ runs its model's image. Once a
# release carries the model, it belongs in ../models/ as a profile.
# Source it, don't run it. Every value is "${VAR:-default}":
#   STRATEGY=dflash2 MEM_FRACTION=0.7 ./serve.sh

GIGA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# The container. image.lock (committed) pins the exact build by its sha256
# digest; IMAGE_DIGEST set in the shell wins. The tag is a multi-platform index:
# Docker Hub showed index 5594d130ef19... (arm64 manifest 2df7e8dbfdc6..., 16.3 GB
# compressed), SGLang daba845f (2026-12-02 15:54 -0800), pushed 2026-12-03 01:02
# UTC; that index digest is what image.lock holds and `docker pull` reports.
IMAGE="${IMAGE:-lmsysorg/sglang}"
IMAGE_TAG="${IMAGE_TAG:-nightly-dev-cu13-20261203-daba845f}"
if [ -z "${IMAGE_DIGEST:-}" ] && [ -f "$GIGA_ROOT/image.lock" ]; then
  IMAGE_DIGEST="$(tr -d '[:space:]' < "$GIGA_ROOT/image.lock")"
fi
IMAGE_DIGEST="${IMAGE_DIGEST:-}"
EXPECT_PREFIX="${EXPECT_PREFIX-5594d130ef19}"
image_ref() {
  if [ -n "$IMAGE_DIGEST" ]; then echo "$IMAGE@$IMAGE_DIGEST"; else echo "$IMAGE:$IMAGE_TAG"; fi
}
CONTAINER_NAME="${CONTAINER_NAME:-gb10-sglang-gigachat4}"
# Before the start, with the GPU idle: drop the page cache and compact free
# memory (../scripts/mem-prep.sh). 0 = memory as it is.
MEM_PREP="${MEM_PREP:-1}"

# The weights: the FP8 instruct checkpoint (~41 GB: blockwise FP8, the MTP layer
# and the DFlash2 draft in dflash_draft/), at the revision this directory was
# written against:
#   ../scripts/mem-prep.sh idle && hf download ai-sage/GigaChat4-37B-A4B \
#     --revision 1b4ca599016ae8171b67e288811146219c93eea7 \
#     --local-dir /models/ai-sage/GigaChat4-37B-A4B
# Noncommercial License 1.0 (LICENSE.txt): personal, research and testing use;
# no commercial use of the model, its derivatives or its outputs. Mounted at
# the same path, read-only.
MODEL_DIR="${MODEL_DIR:-/models/ai-sage/GigaChat4-37B-A4B}"
MODEL_RO="${MODEL_RO:-1}"

# JIT kernel and compile caches, kept between runs (root-owned: the container
# runs as root).
CACHE_DIR="${CACHE_DIR:-$HOME/.cache/gb10-sglang-gigachat4}"

# The API: OpenAI-compatible at http://HOST:PORT/v1, 8888 like ../serve.sh, so
# ../bench/ works unchanged; one server at a time (one pool of memory).
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8888}"
API_KEY="${API_KEY:-}"

# PROFILE=1: for ../bench/profile_decode.py (where a decode step's time goes).
# Newer SGLang opens /start_profile only with an admin API key, so one is set
# (ADMIN_API_KEY, else a random one saved to $CACHE_DIR/admin-api-key, mode
# 600, where the script finds it), and PROFILE_DIR is mounted at the same path
# so the server's traces land on the host. The key guards only the admin
# endpoints; the API stays as API_KEY says.
PROFILE="${PROFILE:-0}"
PROFILE_DIR="${PROFILE_DIR:-/tmp/gb10-profile}"
ADMIN_API_KEY="${ADMIN_API_KEY:-}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-gigachat4-37b}"

# Speculative decoding, the model card's two:
#   mtp      the checkpoint's one MTP layer, reused for MTP_STEPS draft steps
#            (EAGLE 3/1/4 in the card's recipe: 3 steps, top-1, 4 verified)
#   dflash2  the bundled 5-layer DFlash2 draft (MODEL_DIR/dflash_draft, BF16,
#            block of 8: an anchor and 7 proposals), the cookbook's flags
#   off      plain decode
STRATEGY="${STRATEGY:-mtp}"
MTP_STEPS="${MTP_STEPS:-3}"
MTP_DRAFT_TOKENS="${MTP_DRAFT_TOKENS:-4}"
DFLASH_BLOCK="${DFLASH_BLOCK:-8}"
DRAFT_DIR="${DRAFT_DIR:-$MODEL_DIR/dflash_draft}"
# The draft's dense MLA attention (the cookbook's flashinfer). Unknown on SM121.
DRAFT_ATTENTION_BACKEND="${DRAFT_ATTENTION_BACKEND:-flashinfer}"

# Draft vocabulary (MTP only): SGLang's --speculative-token-map, the MTP draft
# scoring only these ids instead of the head's 128K rows (0.65 GB of BF16 read per
# draft step, ~3 ms; 3 steps a round). The target verifies against the full
# vocabulary, so answers do not change; a token outside the list just cannot be
# drafted. Build the list from this model's own answers, with the server up:
#   python3 ../bench/draft_vocab.py --tokenizer $MODEL_DIR/tokenizer.json \
#     --out draft-vocab-{n}.json --n 16384 32768 65536
# DRAFT_VOCAB=auto (default): draft-vocab-32768.json here when it exists and
# STRATEGY=mtp, else no list (a note says how to build it). 1: that file, required.
# <file.json>: another list. 0: off. Measured with a 32K list: +9% code, +8% / +6%
# Russian / English prose (README).
DRAFT_VOCAB="${DRAFT_VOCAB:-auto}"
DRAFT_VOCAB_DEFAULT="${DRAFT_VOCAB_DEFAULT:-$GIGA_ROOT/draft-vocab-32768.json}"

# DSA on GB10. SGLang's defaults for SM12x are SM90 / SM100 kernels; its one
# sparse MLA kernel for SM120/SM121 (FlashInfer's, flashinfer_sparse_mla) is
# gated to GLM with an FP8 KV cache. DSA_SM12=1 opens that path to GigaChat 4
# (patches/sglang_gigachat4_dsa_sm12.py; same MLA geometry as DeepSeek's) and
# keeps the KV cache FP8. DSA_SM12=0 leaves SGLang as shipped, for trying its
# other backends by hand: DSA_PREFILL / DSA_DECODE (--dsa-prefill-backend /
# --dsa-decode-backend, e.g. tilelang for both with fp8_e4m3; empty = SGLang's
# choice) and KV_DTYPE (empty = SGLang's).
DSA_SM12="${DSA_SM12:-1}"
DSA_PREFILL="${DSA_PREFILL:-}"
DSA_DECODE="${DSA_DECODE:-}"
KV_DTYPE="${KV_DTYPE:-fp8_e4m3}"

# --mem-fraction-static: the FP8 weights take ~41 GB of the 128; 0.75 leaves the
# KV pool (MLA, ~0.6 KB a token a layer in FP8, 8 such layers), the GDN states
# and the draft the rest. The 27B runs 0.80-0.85 here; 0.85 and up needs
# ../scripts/host-tuning.sh (earlyoom).
MEM_FRACTION="${MEM_FRACTION:-0.75}"
# Concurrent requests and context; empty = SGLang's own choice (context: the
# model's 1M).
MAX_RUNNING="${MAX_RUNNING:-}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-}"
# Prefill scheduling, as on Inkling: N decode rounds between two chunks of a long
# prompt, so other streams do not stop for the whole prefill. 0 / empty = SGLang's.
PREFILL_DECODE_INTERVAL="${PREFILL_DECODE_INTERVAL-1}"
CHUNKED_PREFILL="${CHUNKED_PREFILL:-}"
REASONING_PARSER="${REASONING_PARSER-gigachat4}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER-gigachat4}"

# Thinking switch. GigaChat 4's template and parser read chat_template_kwargs
# "reasoning" (default on) and nothing else, so a client's enable_thinking=false
# (what ../bench/ sends) did nothing. PATCH_THINKING=1 applies
# patches/sglang_gigachat4_thinking.py: enable_thinking / thinking also set
# "reasoning" unless the request names it.
PATCH_THINKING="${PATCH_THINKING:-1}"

# Inference-time edits (patches/gb10_gigachat4_edit.py, hooked into SGLang's
# GigaChat4ForCausalLM by patches/sglang_gigachat4_edit_hook.py); the weights
# stay as they are, the hooks act on what the FP8 model computes. Both apply to
# every request of the server; the MTP / DFlash2 draft is not edited.
#
# ABLATE: a Lucid abliteration edit (.npz: per-layer direction, strengths for
# attention / shared expert / routed experts, post-norm gains), applied as
# y' = y - s P (P^T y) on each writer's output, which is what Lucid's weight edit
# W' = W - s P P^T W does. ABLATE=1 takes kabachuha's (refusals 267 -> 10 of 300,
# KL 0.11 on its card; Lucid fingerprint 60f8aabf82092cf7), once:
#   hf download kabachuha/GigaChat-4-37B-Lucid-LoRA-GGUF \
#     --revision 6c520ac0874dbb4f01fd2ae61a927720edc311e0 --include '*.npz' \
#     --local-dir /models/kabachuha/GigaChat-4-37B-Lucid-LoRA-GGUF
# ABLATE=<path> another edit file. ABLATE_ALPHA multiplies every strength (1 =
# as published; strengths here run to 6.9 on attention, tuned for that value).
ABLATE="${ABLATE:-}"
ABLATE_FILE_DEFAULT="${ABLATE_FILE_DEFAULT:-/models/kabachuha/GigaChat-4-37B-Lucid-LoRA-GGUF/edit-trial21-3ref-150-0.11kl.npz}"
ABLATE_ALPHA="${ABLATE_ALPHA:-1.0}"
# STEER: llama.cpp control vectors added to the residual stream after each layer
# (as --control-vector-scaled), comma-separated <file>:<scale>, or a pole name of
# kabachuha's set with its scale: STEER=optimism:1.5 takes
# <STEER_DIR>/*__optimism.gguf at 1.5 and that axis' *__debias.gguf at 1.0, as
# its card says to. Poles: optimism nihilism compassion sadism empathy sociopathy
# honesty machiavellianism humility narcissism simple ornate. Once:
#   hf download kabachuha/GigaChat4-37B-A4B-control-vectors \
#     --revision 17f7a9c0a0cfc4b37e86ac5949938da9510000b0 --include '*.gguf' \
#     --local-dir /models/kabachuha/GigaChat4-37B-A4B-control-vectors
STEER="${STEER:-}"
STEER_DIR="${STEER_DIR:-/models/kabachuha/GigaChat4-37B-A4B-control-vectors}"

# Refuse to start without this much MemAvailable (GiB). Empty = what
# MEM_FRACTION takes of the pool, plus 4 (JIT compilers at first boot).
MIN_FREE_GIB="${MIN_FREE_GIB:-}"

# Anything else: sglang serve flags, appended last so they win; and extra
# environment for the container, space-separated NAME=value pairs.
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
