#!/usr/bin/env bash
# Serve thinkingmachines/Inkling-2-Mini (26B looped MoE, 5.4B active, text
# and images) on one DGX Spark with SGLang in LMSYS's inkling-2-mini
# container, in the foreground (Ctrl-C stops it). The SGLang cookbook's DGX
# Spark recipe, with its values as knobs (config.sh):
#
#   ./pull.sh                           once: the container, pinned by image.lock
#   ./serve.sh                          the DFlash2 draft (8 tokens; download: config.sh)
#   STRATEGY=dspark ./serve.sh          the cookbook's DSpark recipe (8 draft tokens)
#   STRATEGY=balanced ./serve.sh        plain decode
#   MEM_FRACTION=0.7 ./serve.sh         more KV than the recipe's 0.45
#   DRAFT_TOKENS=12 ./serve.sh          a draft-token sweep point
#   PROFILE=1 ./serve.sh                profiler on, for ../bench/profile_decode.py
#   EXTRA_ARGS='--max-running-requests 8' ./serve.sh
#
# Then, as for the SGLang profiles (same port, bench/ unchanged):
#   python3 ../bench/perf.py
set -euo pipefail

. "$(dirname "${BASH_SOURCE[0]}")/config.sh"

need_docker
ref="$(image_ref)"
if ! docker image inspect "$ref" >/dev/null 2>&1; then
  echo "container $ref not here: run $INKLING_ROOT/pull.sh first" >&2
  exit 1
fi
[ -n "$IMAGE_DIGEST" ] || echo "warning: no image.lock, running whatever $IMAGE:$IMAGE_TAG is locally (./pull.sh pins it)" >&2
[ -f "$MODEL_DIR/config.json" ] || {
  echo "no checkpoint at $MODEL_DIR (config.json missing); download: see MODEL_DIR in $INKLING_ROOT/config.sh" >&2
  exit 1; }

case "$STRATEGY" in
  dspark|balanced) ;;
  dflash2)
    [ -f "$DRAFT_DIR/config.json" ] && [ -f "$DRAFT_DIR/model.safetensors" ] || {
      echo "no DFlash2 draft at $DRAFT_DIR: download it, see DRAFT_DIR in $INKLING_ROOT/config.sh" >&2
      exit 1; }
    patch_file="$INKLING_ROOT/patches/sglang_inkling_dflash2.py"
    [ "$(sha256sum "$patch_file" | cut -d' ' -f1)" = "$DFLASH2_PATCH_SHA256" ] || {
      echo "$patch_file is not the pinned patch (sha256 $DFLASH2_PATCH_SHA256)" >&2
      exit 1; }
    ;;
  *) echo "STRATEGY must be dspark, balanced or dflash2, not '$STRATEGY'" >&2; exit 2 ;;
esac

# One server at a time: the native SGLang service, a llama.cpp server or
# another container would hold the memory, and any HTTP answer on the port
# means it is taken.
if pgrep -f "sglang.launch_server" >/dev/null 2>&1; then
  echo "an SGLang server is running: stop it first (sudo systemctl stop gb10-sglang, or Ctrl-C it)" >&2
  exit 1
fi
for c in gb10-vllm-ernie gb10-vllm-ling gb10-vllm-inkling gb10-vllm-b12x gb10-sglang-gigachat4 gb10-sglang-qwen4 qwen38-flash tfv41-r0 gb10-vllm-dsv41 glm53-flash-tf qwen38-flash-v034; do
  docker ps --format '{{.Names}}' | grep -qx "$c" && { echo "container $c (another model server) runs: stop it first" >&2; exit 1; }
done
if docker ps --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
  echo "container $CONTAINER_NAME already runs (docker stop $CONTAINER_NAME)" >&2
  exit 1
fi
if [ "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/v1/models" 2>/dev/null)" != 000 ]; then
  echo "something already serves :$PORT" >&2
  exit 1
fi
# GB10 memory before the start (../scripts/mem-prep.sh): page cache dropped, free memory compacted.
mem_line=$("$INKLING_ROOT/../scripts/mem-prep.sh" "$([ "$MEM_PREP" = 1 ] && echo prep || echo status)" 2>&1 || true)
if [ -z "$MIN_FREE_GIB" ]; then
  MIN_FREE_GIB=$(awk -v u="$MEM_FRACTION" '/^MemTotal:/ { printf "%d", u * $2 / 1048576 + 4 }' /proc/meminfo)
fi
avail_gib=$(awk '/^MemAvailable:/ { printf "%d", $2 / 1048576 }' /proc/meminfo)
if [ "$avail_gib" -lt "$MIN_FREE_GIB" ]; then
  echo "only $avail_gib GiB available (MIN_FREE_GIB=$MIN_FREE_GIB): something else holds memory" >&2
  ps -eo pid,rss,args --sort=-rss | awk 'NR > 1 && NR <= 6 {
    printf "  pid %-8s %6.1f GiB  %s\n", $1, $2 / 1048576, substr($0, index($0, $3), 90) }' >&2
  exit 1
fi

mkdir -p "$CACHE_DIR"/{cache,triton}

# The recipe's environment for DGX Spark.
envs=(MAX_JOBS=4 HF_HUB_OFFLINE=1)
if [ "$STRATEGY" = dspark ]; then
  envs+=(
    SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=1
    SGLANG_OPT_DSV41_DSPARK_MID_FOLD=1
    SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE=1
    SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS=1
  )
fi
# REASONING_EFFORT as a number (SGLang's env takes only numbers).
effort_number() {
  case "$1" in
    none) echo 0.0 ;; minimal) echo 0.1 ;; low) echo 0.2 ;; medium) echo 0.7 ;;
    high) echo 0.9 ;; xhigh|max) echo 0.99 ;;
    *) [[ "$1" =~ ^0(\.[0-9]+)?$ ]] || { echo "REASONING_EFFORT must be a name or a number in [0, 0.99], not '$1'" >&2; exit 2; }
       echo "$1" ;;
  esac
}
if [ -n "$REASONING_EFFORT" ]; then effort_number "$REASONING_EFFORT" >/dev/null || exit 2; fi
[ -n "$REASONING_EFFORT" ] && envs+=(SGLANG_INKLING_DEFAULT_REASONING_EFFORT="$(effort_number "$REASONING_EFFORT")")
# EXTRA_ENV replaces a value above of the same name instead of adding a second
# one: docker passes both, and Python's os.environ keeps the first.
# shellcheck disable=SC2206  # EXTRA_ENV is a NAME=value list, split on purpose
extra_env=($EXTRA_ENV)
for e in "${extra_env[@]}"; do
  for i in "${!envs[@]}"; do
    [ "${envs[$i]%%=*}" = "${e%%=*}" ] && unset 'envs[i]'
  done
  envs+=("$e")
done

docker_args=(
  --rm --init --name "$CONTAINER_NAME"
  --gpus all --ipc host --network host --shm-size 16g
  --ulimit memlock=-1 --ulimit stack=67108864
  --stop-timeout 30
  -v "$MODEL_DIR:$MODEL_DIR$([ "$MODEL_RO" = 1 ] && echo :ro)"
  -v "$CACHE_DIR/cache:/root/.cache"
  -v "$CACHE_DIR/triton:/root/.triton"
)
# Patches applied in the container (their changes go with it, --rm) before
# sglang starts: the DFlash2 compatibility patch, the thinking switch.
patches=()
[ "$STRATEGY" = dflash2 ] && patches+=(sglang_inkling_dflash2.py) && docker_args+=(-v "$DRAFT_DIR:$DRAFT_DIR:ro")
[ "$PATCH_THINKING" = 1 ] && patches+=(sglang_inkling_thinking.py)
if [ ${#patches[@]} -gt 0 ]; then
  docker_args+=(-v "$INKLING_ROOT/patches:/gb10-patches:ro" -e "GB10_PATCHES=${patches[*]}" --entrypoint bash)
else
  docker_args+=(--entrypoint sglang)
fi
if [ "$PROFILE" = 1 ]; then
  mkdir -p "$PROFILE_DIR"
  docker_args+=(-v "$PROFILE_DIR:$PROFILE_DIR")
  if [ -z "$ADMIN_API_KEY" ]; then
    ADMIN_API_KEY=$(head -c 24 /dev/urandom | base64 | tr -d '/+=')
    (umask 077; printf '%s\n' "$ADMIN_API_KEY" > "$CACHE_DIR/admin-api-key")
  fi
fi
[ -t 0 ] && [ -t 1 ] && docker_args+=(-it)
for e in "${envs[@]}"; do docker_args+=(-e "$e"); done

# The cookbook's dgx-spark cells, flag for flag; --served-model-name and
# --enable-metrics added (bench/ reads the metrics: accept length, queue).
args=(
  serve
  --model-path "$MODEL_DIR"
  --served-model-name "$SERVED_MODEL_NAME"
  --tp 1 --ep 1
  --attention-backend fa4
  --dtype bfloat16
  --page-size 128
  --mem-fraction-static "$MEM_FRACTION"
  --grammar-backend xgrammar
  --enable-metrics
  --host "$HOST" --port "$PORT"
)
[ "$STRATEGY" = dspark ] && args+=(--speculative-algorithm DSPARK --speculative-num-draft-tokens "$DRAFT_TOKENS")
[ "$STRATEGY" = dflash2 ] && args+=(--speculative-algorithm DFLASH --speculative-draft-model-path "$DRAFT_DIR"
  --speculative-num-draft-tokens "$DRAFT_TOKENS" --speculative-draft-attention-backend fa4)
[ "$MULTIMODAL" = 1 ] && args+=(--enable-multimodal)
[ -n "$REASONING_PARSER" ] && args+=(--reasoning-parser "$REASONING_PARSER")
[ -n "$TOOL_CALL_PARSER" ] && args+=(--tool-call-parser "$TOOL_CALL_PARSER")
[ -n "$MAX_RUNNING" ] && args+=(--max-running-requests "$MAX_RUNNING")
[ -n "$CONTEXT_LENGTH" ] && args+=(--context-length "$CONTEXT_LENGTH")
[ -n "$PREFILL_DECODE_INTERVAL" ] && [ "$PREFILL_DECODE_INTERVAL" != 0 ] && args+=(--prefill-decode-interval "$PREFILL_DECODE_INTERVAL")
[ -n "$CHUNKED_PREFILL" ] && args+=(--chunked-prefill-size "$CHUNKED_PREFILL")
[ -n "$API_KEY" ] && args+=(--api-key "$API_KEY")
[ "$PROFILE" = 1 ] && args+=(--admin-api-key "$ADMIN_API_KEY")
# shellcheck disable=SC2206  # EXTRA_ARGS is a flag list, split on purpose
[ -n "$EXTRA_ARGS" ] && args+=($EXTRA_ARGS)

echo "image   $ref"
echo "model   $MODEL_DIR (revision $(head -1 "$MODEL_DIR/.cache/huggingface/download/config.json.metadata" 2>/dev/null || echo unknown))"
echo "serve   $STRATEGY$([ "$STRATEGY" != balanced ] && echo " ($DRAFT_TOKENS draft tokens)"), mem $MEM_FRACTION," \
  "ctx ${CONTEXT_LENGTH:-model default}, running ${MAX_RUNNING:-SGLang default}, images $([ "$MULTIMODAL" = 1 ] && echo on || echo off)," \
  "prefill chunk ${CHUNKED_PREFILL:-8192}, decode rounds between chunks ${PREFILL_DECODE_INTERVAL:-0}"
echo "listen  http://$HOST:$PORT/v1 as \"$SERVED_MODEL_NAME\""
echo "effort  default ${REASONING_EFFORT:-0.9}$([ "$PATCH_THINKING" = 1 ] && echo ", enable_thinking=false -> none (patch)")"
[ -n "$mem_line" ] && echo "${mem_line#\[*\] }"
[ "$STRATEGY" = dflash2 ] && echo "draft   $DRAFT_DIR, patch patches/sglang_inkling_dflash2.py"
[ "$PROFILE" = 1 ] && echo "profile traces to $PROFILE_DIR, admin key in $CACHE_DIR/admin-api-key (python3 ../bench/profile_decode.py)"
echo
if [ ${#patches[@]} -gt 0 ]; then
  exec docker run "${docker_args[@]}" "$ref" -c \
    'for p in $GB10_PATCHES; do python3 "/gb10-patches/$p" >/dev/null || exit 1; done; exec sglang "$@"' bash "${args[@]}"
fi
exec docker run "${docker_args[@]}" "$ref" "${args[@]}"
