# shellcheck shell=bash disable=SC2034  # read by the scripts in this directory
# Diffbot's serving recipe for Inkling-2-Mini on one DGX Spark
# (diffbot/Inkling-2-Mini-DFlash2-DGX-Spark, Apache-2.0): the LMSYS SGLang image
# ../sglang-inkling runs (the same digest), their kernel patches mounted into it,
# their t5a DFlash2 drafter (fine-tuned for agentic coding and long code) and its
# pre-quantized mix. Their recipe/serve.sh builds the container; this directory
# fetches it at a pinned revision and starts it the way the other servers here
# start (port 8888, every address, no key, memory prepared, in the foreground),
# with ../sglang-inkling's thinking switch added. Nothing of Diffbot's is copied
# into this repository.
# Source it, don't run it. Every value is "${VAR:-default}".

IDB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Diffbot's repository (~1.6 GB: drafter/, drafter-mix/, recipe/), release 1.1.
DIFFBOT_REPO="${DIFFBOT_REPO:-diffbot/Inkling-2-Mini-DFlash2-DGX-Spark}"
DIFFBOT_REVISION="${DIFFBOT_REVISION:-ce70087a73d806c46540952d7a3d768a685027d5}"
DIFFBOT_DIR="${DIFFBOT_DIR:-/models/$DIFFBOT_REPO}"

# The base weights. Their serve.sh checks every file it reads against
# thinkingmachines/Inkling-2-Mini at 1fb4134b (recipe/base-1fb4134b.sha256).
# ../sglang-inkling serves ed40e7da, the next commit, which only adds "dtype" to
# config.json: the weights are the same bytes. ./fetch.sh base builds BASE_DIR
# from OUR_BASE_DIR with hard links (no second 20 GB) and 1fb4134b's config.json;
# without OUR_BASE_DIR it downloads 1fb4134b.
BASE_REPO="${BASE_REPO:-thinkingmachines/Inkling-2-Mini}"
BASE_REVISION="${BASE_REVISION:-1fb4134b9a74f9681054f4ef82e4bf1f458a2337}"
OUR_BASE_DIR="${OUR_BASE_DIR:-/models/thinkingmachines/Inkling-2-Mini}"
BASE_DIR="${BASE_DIR:-/models/thinkingmachines/Inkling-2-Mini-1fb4134b}"
# 1: their sha256 check of BASE_DIR (once per folder, about a minute; a marker in
# CACHE_DIR). 0: skipped, for other weights in BASE_DIR (OpenUncensored's merge:
# not measured by them).
CHECK_BASE="${CHECK_BASE:-1}"

# The server, as ../sglang-inkling: port 8888, model "inkling-2-mini" (theirs too),
# every address of this machine (127.0.0.1 = this machine only).
PORT="${PORT:-8888}"
HOST="${HOST:-0.0.0.0}"
NAME="${NAME:-gb10-sglang-inkling-diffbot}"
# Empty = no key, as on the other servers here (their serve.sh refuses an address
# beyond 127.0.0.1 without one; this script publishes the port itself).
API_KEY="${API_KEY:-}"

# ---- their settings ----
# agentic: 262,144-token context, the configuration they measured; long: 1,048,576
# tokens and image input (--enable-multimodal), otherwise the same.
PROFILE="${PROFILE:-agentic}"
# SGLang's --mem-fraction-static; empty = the profile's 0.82, which leaves the
# host ~20 GB (their runs: 7-10 GB available at the lowest). ../sglang-inkling: 0.45.
MEM="${MEM:-}"
# Kernels compiled at the first start (15-25 min), kept between starts (theirs).
CACHE_DIR="${CACHE_DIR:-$HOME/.cache/inkling2-mini-t5a}"

# ---- ours ----
# ../sglang-inkling's thinking switch: SGLang renders Inkling prompts natively and
# reads only reasoning_effort, so a client's enable_thinking=false did nothing and
# a request naming no effort got 0.9 (their benchmarks ran so).
# PATCH_THINKING=1 applies ../sglang-inkling/patches/sglang_inkling_thinking.py in
# the container before the server starts (none of their files touches
# serving_inkling.py): enable_thinking=false means "none". A request naming
# neither gets REASONING_EFFORT (none, minimal, low, medium, high, xhigh, max or a
# number in [0, 0.99]; empty = 0.9 as shipped). A request's own effort wins.
REASONING_EFFORT="${REASONING_EFFORT-medium}"
PATCH_THINKING="${PATCH_THINKING:-1}"
# Further sglang.launch_server flags, after theirs (unmeasured with their stack),
# e.g. "--prefill-decode-interval 1": shorter pauses of other streams during a long
# prefill (../sglang-inkling, "Prefill scheduling").
EXTRA_ARGS="${EXTRA_ARGS:-}"
# Before the start, with the GPU idle: drop the page cache and compact free memory
# (../scripts/mem-prep.sh). 0 = memory as it is.
MEM_PREP="${MEM_PREP:-1}"
# The start needs MEM x MemTotal + 4 GiB available; empty = that.
MIN_FREE_GIB="${MIN_FREE_GIB:-}"
# 1: leave it running in the background (docker logs -f $NAME; docker rm -f $NAME).
DETACH="${DETACH:-0}"
