# shellcheck shell=bash disable=SC2034  # read by the scripts in this directory
# Shared settings for mistralai/NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano
# Preview) on vLLM, by tonyd2wild's community recipe for one DGX Spark
# (github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark, Apache-2.0). The
# recipe is not copied here: setup.sh clones it at RECIPE_COMMIT and runs its
# own install, and serve.sh / stop.sh run its start.sh / stop.sh with these
# values. Mistral's vLLM fork has no GB10 path (its MoE kernel needs tcgen05);
# the recipe's patch sends sm_121 down the Hopper route with Humming's SM12x
# kernels. Once upstream vLLM or SGLang carries the model, it belongs in
# ../models/ as a profile.
# Source it, don't run it. Every value is "${VAR:-default}":
#   VARIANT=E MTP_TOKENS=3 ./serve.sh

NEMO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# The recipe, pinned. RECIPE_DIR is mounted read-only into the container at
# /recipe (its scripts/serve.sh runs there).
RECIPE_URL="${RECIPE_URL:-https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark.git}"
RECIPE_COMMIT="${RECIPE_COMMIT:-340d87d68cd44bc9f7c4ee44d89de993028b1b9a}"  # 2026-12-17, "Add concurrency benchmark"
STATE_DIR="${STATE_DIR:-$HOME/.cache/gb10-vllm-nemochonk}"
RECIPE_DIR="${RECIPE_DIR:-$STATE_DIR/recipe}"
# The recipe's workspace, mounted at /work: Mistral's fork (src/), the venv,
# JIT caches, logs. An install the recipe made by hand works too:
#   NEMO_HOME=~/nemochonk ./setup.sh   (reuses its fork and venv; fast)
NEMO_HOME="${NEMO_HOME:-$STATE_DIR/nemo}"

# The container: the vllm-omni nightly the recipe names (torch 2.14.0+cu132,
# FlashInfer 0.7.6.post1 with the sm121a JIT cache, aarch64). setup.sh pins the
# digest it pulled in image.lock; IMAGE_DIGEST set in the shell wins. The
# container idles on `sleep infinity`; start / stop act on the vllm process in
# it. It is created once with its mounts: serve.sh makes it again (when no
# server runs in it) if the image, MODEL_DIR, NEMO_HOME or RECIPE_DIR changed.
IMAGE="${IMAGE:-vllm/vllm-omni}"
IMAGE_TAG="${IMAGE_TAG:-nightly-f6e0087788a977e906200deb77e2605f5a9ca5d1}"
if [ -z "${IMAGE_DIGEST:-}" ] && [ -f "$NEMO_ROOT/image.lock" ]; then
  IMAGE_DIGEST="$(tr -d '[:space:]' < "$NEMO_ROOT/image.lock")"
fi
IMAGE_DIGEST="${IMAGE_DIGEST:-}"
image_ref() {
  if [ -n "$IMAGE_DIGEST" ]; then echo "$IMAGE@$IMAGE_DIGEST"; else echo "$IMAGE:$IMAGE_TAG"; fi
}
CONTAINER_NAME="${CONTAINER_NAME:-gb10-vllm-nemochonk}"
# Before the start, with the GPU idle: drop the page cache and compact free
# memory (../scripts/mem-prep.sh). 0 = memory as it is.
MEM_PREP="${MEM_PREP:-1}"

# The weights (63.3 GB: 4 shards, routed experts MXFP4, trunk MXFP8 / BF16,
# Mistral-format params.json and tekken.json), at the revision checked against
# the recipe's scripts/weights.sha256 (the shard hashes on the Hub match it):
#   ../scripts/mem-prep.sh idle && hf download mistralai/NemoChonk-Nano-95B-A7B-Preview \
#     --revision 8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07 \
#     --local-dir /models/mistralai/NemoChonk-Nano-95B-A7B-Preview
# Mistral 5 Ecosystem Open-Weight License (a modified MIT): a separate
# commercial license from Mistral for a Model-as-a-Service business or above
# USD 1B yearly revenue; testing and own use are open. Mounted read-only.
MODEL_DIR="${MODEL_DIR:-/models/mistralai/NemoChonk-Nano-95B-A7B-Preview}"
MODEL_REVISION="${MODEL_REVISION:-8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07}"

# The server (the recipe's knobs, its defaults but the port). Model id
# nemochonk-nano; OpenAI API at http://HOST:PORT/v1 on all interfaces (the
# recipe's serve.sh binds 0.0.0.0 and takes no API key). 8888 like ../serve.sh,
# so ../bench/ works unchanged; one server at a time (one pool of memory).
PORT="${PORT:-8888}"
# E32: INT4-g32 (MSE-clipped) for the bandwidth-heavy trunk, lm_head and MTP,
#      SparseMQA and the MoE latent projections kept in MXFP8 (the recipe's default, fastest)
# E:   the same at group 16 (KL to stock 0.020 instead of 0.028, ~5% slower)
# B:   8-bit MXFP8 trunk + lm_head (KL 0.010, ~25% slower)
# stock: the checkpoint as shipped (KL noise floor 0.0047, 2.4x slower)
# A, S2, C, C_MX8HEAD, D, D16: the recipe's other variants (its README).
VARIANT="${VARIANT:-E32}"
MTP="${MTP:-1}"                # the checkpoint's MTP layer
MTP_TOKENS="${MTP_TOKENS:-3}"  # 3 beat 4 on GB10 in the recipe's runs (71.5 / 90.8 vs 70.0 / 77.8 tok/s)
MAXLEN="${MAXLEN:-1048576}"    # the full context
MAXSEQS="${MAXSEQS:-16}"       # requests at once; more queue (24 and 32 streams queued in our run)
MAXBATCHED="${MAXBATCHED:-8192}"
GMU="${GMU:-0.75}"             # ~5.1-5.4M KV tokens at E32 + MTP 3, ~25 GB left to the system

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

# The values the recipe's scripts read (their common.sh: "${VAR:-default}").
recipe_env() {
  export NEMO_HOME MODEL_DIR PORT VARIANT MTP MTP_TOKENS MAXLEN MAXSEQS MAXBATCHED GMU
  local ref
  ref="$(image_ref)"
  export CONTAINER="$CONTAINER_NAME" IMAGE="$ref"
}

# The recipe's checkout is the pinned commit, its tree unchanged.
recipe_ok() {
  [ -d "$RECIPE_DIR/.git" ] &&
    [ "$(git -C "$RECIPE_DIR" rev-parse HEAD 2>/dev/null)" = "$RECIPE_COMMIT" ] &&
    [ -z "$(git -C "$RECIPE_DIR" status --porcelain 2>/dev/null)" ]
}
