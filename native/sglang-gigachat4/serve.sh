#!/usr/bin/env bash
# Serve ai-sage/GigaChat4-37B-A4B (37B MoE, 4B active, GDN + MLA/DSA hybrid,
# FP8) on one DGX Spark with SGLang in LMSYS's nightly container, in the
# foreground (Ctrl-C stops it). Knobs in config.sh:
#
#   ./pull.sh                           once: the container, pinned by image.lock
#   ./serve.sh                          MTP (the card's recipe: 3 steps, 4 verified)
#   STRATEGY=dflash2 ./serve.sh         the bundled DFlash2 draft (block 8)
#   STRATEGY=off ./serve.sh             plain decode
#   DSA_SM12=0 DSA_PREFILL=tilelang DSA_DECODE=tilelang ./serve.sh
#                                       SGLang's own DSA kernels instead of the SM12 path
#   EXTRA_ARGS='--max-running-requests 8' ./serve.sh
#   PROFILE=1 ./serve.sh                profiler on, for ../bench/profile_decode.py
#
# Then, as for the other servers here (same port, bench/ unchanged):
#   python3 ../bench/perf.py --only decode decode-ru decode-en
set -euo pipefail

. "$(dirname "${BASH_SOURCE[0]}")/config.sh"

need_docker
ref="$(image_ref)"
if ! docker image inspect "$ref" >/dev/null 2>&1; then
  echo "container $ref not here: run $GIGA_ROOT/pull.sh first" >&2
  exit 1
fi
[ -n "$IMAGE_DIGEST" ] || echo "warning: no image.lock, running whatever $IMAGE:$IMAGE_TAG is locally (./pull.sh pins it)" >&2
[ -f "$MODEL_DIR/config.json" ] || {
  echo "no checkpoint at $MODEL_DIR (config.json missing); download: see MODEL_DIR in $GIGA_ROOT/config.sh" >&2
  exit 1; }

case "$STRATEGY" in
  mtp|off) ;;
  dflash2)
    [ -f "$DRAFT_DIR/config.json" ] || {
      echo "no DFlash2 draft at $DRAFT_DIR (it comes with the checkpoint's download: dflash_draft/)" >&2
      exit 1; }
    ;;
  *) echo "STRATEGY must be mtp, dflash2 or off, not '$STRATEGY'" >&2; exit 2 ;;
esac
# The edits: ABLATE -> one .npz, STEER -> <file>:<scale> items, each file checked.
ablate_file=""
case "$ABLATE" in
  ''|0) ;;
  1) ablate_file="$ABLATE_FILE_DEFAULT" ;;
  *) ablate_file="$ABLATE" ;;
esac
if [ -n "$ablate_file" ] && [ ! -f "$ablate_file" ]; then
  echo "ABLATE: no edit file at $ablate_file (download: see ABLATE in $GIGA_ROOT/config.sh)" >&2
  exit 1
fi
steer_items=() steer_axes=" "
for item in ${STEER//,/ }; do
  scale="${item##*:}"; name="${item%:*}"
  [ "$scale" = "$item" ] && { scale=1.0; name="$item"; }
  [[ "$scale" =~ ^-?[0-9]+(\.[0-9]+)?$ ]] || { echo "STEER: '$item' is not <file or pole>:<scale>" >&2; exit 2; }
  if [ -f "$name" ]; then
    steer_items+=("$name:$scale")
    continue
  fi
  # a pole of kabachuha's set: its file and, once per axis, the axis' debias at 1.0
  pole_file=$(compgen -G "$STEER_DIR/*__$name.gguf" | head -1 || true)
  [ -n "$pole_file" ] || { echo "STEER: '$name' is neither a file nor a pole in $STEER_DIR (download: see STEER in $GIGA_ROOT/config.sh)" >&2; exit 1; }
  axis="${pole_file%__*}"
  if [[ "$steer_axes" != *" $axis "* ]]; then
    [ -f "${axis}__debias.gguf" ] || { echo "STEER: no ${axis}__debias.gguf beside $pole_file" >&2; exit 1; }
    steer_items+=("${axis}__debias.gguf:1.0")
    steer_axes+="$axis "
  fi
  steer_items+=("$pole_file:$scale")
done
steer_spec=$(IFS=,; echo "${steer_items[*]}")

vocab_file=""
vocab_note=""
case "$DRAFT_VOCAB" in
  ''|0) ;;
  auto)
    if [ "$STRATEGY" = mtp ]; then
      if [ -f "$DRAFT_VOCAB_DEFAULT" ]; then
        vocab_file="$DRAFT_VOCAB_DEFAULT"
      else
        vocab_note="no $(basename "$DRAFT_VOCAB_DEFAULT") here: the draft scores the full vocabulary (+6-9% with a list; see DRAFT_VOCAB in config.sh)"
      fi
    fi ;;
  1) vocab_file="$DRAFT_VOCAB_DEFAULT" ;;
  *) vocab_file="$DRAFT_VOCAB" ;;
esac
if [ -n "$vocab_file" ]; then
  [ "$STRATEGY" = mtp ] || { echo "DRAFT_VOCAB is for STRATEGY=mtp (SGLang's token map is an EAGLE draft feature)" >&2; exit 2; }
  [ -f "$vocab_file" ] || { echo "DRAFT_VOCAB: no $vocab_file (build it: see DRAFT_VOCAB in $GIGA_ROOT/config.sh)" >&2; exit 1; }
  vocab_file="$(cd "$(dirname "$vocab_file")" && pwd)/$(basename "$vocab_file")"
  vocab_n=$(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["ids"]))' "$vocab_file") ||
    { echo "DRAFT_VOCAB: $vocab_file is not a draft-vocab JSON (bench/draft_vocab.py)" >&2; exit 1; }
fi

if [ "$DSA_SM12" = 1 ] && [ "$KV_DTYPE" != fp8_e4m3 ]; then
  echo "DSA_SM12=1 is the FP8-KV path: KV_DTYPE must be fp8_e4m3 (or DSA_SM12=0)" >&2
  exit 2
fi

# One server at a time: the native SGLang service or another model container
# would hold the memory, and any HTTP answer on the port means it is taken.
if pgrep -f "sglang.launch_server" >/dev/null 2>&1; then
  echo "an SGLang server is running: stop it first (sudo systemctl stop gb10-sglang, or Ctrl-C it)" >&2
  exit 1
fi
for c in gb10-vllm-ernie gb10-vllm-ling gb10-vllm-inkling gb10-sglang-inkling gb10-vllm-b12x gb10-sglang-qwen4 qwen38-flash tfv41-r0 gb10-vllm-dsv41 glm53-flash-tf qwen38-flash-v034; do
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
mem_line=$("$GIGA_ROOT/../scripts/mem-prep.sh" "$([ "$MEM_PREP" = 1 ] && echo prep || echo status)" 2>&1 || true)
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

envs=(MAX_JOBS=4 HF_HUB_OFFLINE=1)
# EXTRA_ENV replaces a value above of the same name instead of adding a second one.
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
# sglang starts.
patches=()
[ "$DSA_SM12" = 1 ] && patches+=(sglang_gigachat4_dsa_sm12.py)
[ "$PATCH_THINKING" = 1 ] && patches+=(sglang_gigachat4_thinking.py)
if [ -n "$ablate_file" ] || [ -n "$steer_spec" ]; then
  patches+=(sglang_gigachat4_edit_hook.py)
  edit_dirs=()
  [ -n "$ablate_file" ] && edit_dirs+=("$(dirname "$ablate_file")") &&
    docker_args+=(-e "GB10_ABLATE=$ablate_file" -e "GB10_ABLATE_ALPHA=$ABLATE_ALPHA")
  [ -n "$steer_spec" ] && docker_args+=(-e "GB10_STEER=$steer_spec")
  for it in "${steer_items[@]}"; do edit_dirs+=("$(dirname "${it%:*}")"); done
  for d in $(printf '%s\n' "${edit_dirs[@]}" | sort -u); do docker_args+=(-v "$d:$d:ro"); done
fi
if [ -n "$vocab_file" ]; then
  docker_args+=(-v "$(dirname "$vocab_file"):$(dirname "$vocab_file"):ro" -e "GB10_DRAFT_VOCAB=$vocab_file")
fi
if [ ${#patches[@]} -gt 0 ] || [ -n "$vocab_file" ]; then
  docker_args+=(-v "$GIGA_ROOT/patches:/gb10-patches:ro" -e "GB10_PATCHES=${patches[*]}" --entrypoint bash)
else
  docker_args+=(--entrypoint sglang)
fi
if [ "$PROFILE" = 1 ]; then
  mkdir -p "$PROFILE_DIR" "$CACHE_DIR"
  docker_args+=(-v "$PROFILE_DIR:$PROFILE_DIR")
  if [ -z "$ADMIN_API_KEY" ]; then
    ADMIN_API_KEY=$(head -c 24 /dev/urandom | base64 | tr -d '/+=')
    (umask 077; printf '%s\n' "$ADMIN_API_KEY" > "$CACHE_DIR/admin-api-key")
  fi
fi
[ -t 0 ] && [ -t 1 ] && docker_args+=(-it)
for e in "${envs[@]}"; do docker_args+=(-e "$e"); done

# The card's recipe (TP1, reasoning / tool parsers), with --served-model-name,
# --enable-metrics (bench/ reads accept length and queue) and this directory's knobs.
args=(
  serve
  --model-path "$MODEL_DIR"
  --served-model-name "$SERVED_MODEL_NAME"
  --tp 1
  --mem-fraction-static "$MEM_FRACTION"
  --enable-metrics
  --host "$HOST" --port "$PORT"
)
[ -n "$KV_DTYPE" ] && args+=(--kv-cache-dtype "$KV_DTYPE")
[ -n "$DSA_PREFILL" ] && args+=(--dsa-prefill-backend "$DSA_PREFILL")
[ -n "$DSA_DECODE" ] && args+=(--dsa-decode-backend "$DSA_DECODE")
case "$STRATEGY" in
  mtp) [ -n "$vocab_file" ] && args+=(--speculative-token-map /tmp/gb10-draft-vocab.pt)
       args+=(--speculative-algorithm EAGLE --speculative-num-steps "$MTP_STEPS"
              --speculative-eagle-topk 1 --speculative-num-draft-tokens "$MTP_DRAFT_TOKENS") ;;
  dflash2) docker_args+=(-v "$DRAFT_DIR:$DRAFT_DIR:ro")
           args+=(--speculative-algorithm DFLASH --speculative-dflash-block-size "$DFLASH_BLOCK"
                  --speculative-draft-model-path "$DRAFT_DIR"
                  --speculative-draft-model-quantization unquant
                  --speculative-draft-attention-backend "$DRAFT_ATTENTION_BACKEND") ;;
esac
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

case "$STRATEGY" in
  mtp) spec="MTP ($MTP_STEPS steps, $MTP_DRAFT_TOKENS verified${vocab_file:+, draft vocab $vocab_n ids})" ;;
  dflash2) spec="DFlash2 (block $DFLASH_BLOCK, draft attention $DRAFT_ATTENTION_BACKEND)" ;;
  *) spec="no draft" ;;
esac
echo "image   $ref"
echo "model   $MODEL_DIR (revision $(head -1 "$MODEL_DIR/.cache/huggingface/download/config.json.metadata" 2>/dev/null || echo unknown))"
echo "serve   $spec, mem $MEM_FRACTION, KV ${KV_DTYPE:-SGLang default}, ctx ${CONTEXT_LENGTH:-model default}," \
  "running ${MAX_RUNNING:-SGLang default}"
echo "dsa     $([ "$DSA_SM12" = 1 ] && echo "SM12 FP8 sparse MLA path (patch)" || echo "SGLang as shipped")" \
  "prefill ${DSA_PREFILL:-auto}, decode ${DSA_DECODE:-auto} (the boot log says which: 'Set DSA backends')"
[ -n "$ablate_file" ] && echo "ablate  $ablate_file, alpha $ABLATE_ALPHA (log: GB10_ABLATE ... fingerprint)"
[ -n "$steer_spec" ] && echo "steer   $steer_spec"
[ -n "$vocab_note" ] && echo "note    $vocab_note"
echo "listen  http://$HOST:$PORT/v1 as \"$SERVED_MODEL_NAME\""
[ "$PROFILE" = 1 ] && echo "profile traces to $PROFILE_DIR, admin key in $CACHE_DIR/admin-api-key (python3 ../bench/profile_decode.py)"
echo "think   reasoning on by default$([ "$PATCH_THINKING" = 1 ] && echo "; enable_thinking=false -> reasoning=false (patch)")"
[ -n "$mem_line" ] && echo "${mem_line#\[*\] }"
echo
if [ ${#patches[@]} -gt 0 ] || [ -n "$vocab_file" ]; then
  # the token map: SGLang reads a torch.save'd list (spec_utils.load_token_map)
  exec docker run "${docker_args[@]}" "$ref" -c \
    'export PYTHONPATH=/gb10-patches${PYTHONPATH:+:$PYTHONPATH}; for p in $GB10_PATCHES; do out=$(python3 "/gb10-patches/$p") || exit 1; echo "patch $p: $out"; done; if [ -n "$GB10_DRAFT_VOCAB" ]; then python3 -c "import json, sys, torch; ids = [int(i) for i in json.load(open(sys.argv[1]))[\"ids\"]]; torch.save(ids, sys.argv[2]); print(\"draft vocab:\", len(ids), \"ids from\", sys.argv[1])" "$GB10_DRAFT_VOCAB" /tmp/gb10-draft-vocab.pt || exit 1; fi; exec sglang "$@"' bash "${args[@]}"
fi
exec docker run "${docker_args[@]}" "$ref" "${args[@]}"
