#!/usr/bin/env bash
# Serve Qwen/Qwen4-35B-A3B (35B MoE, ~3B active, GDN + QSA hybrid, n-gram
# embeddings, text / images / video) on one DGX Spark with SGLang in LMSYS's
# qwen4 container, in the foreground (Ctrl-C stops it). The cookbook's DGX
# Spark recipe as knobs (config.sh):
#
#   ./pull.sh                          once: the container, pinned by image.lock
#   ./serve.sh                         RadixArk's NVFP4 + FP8 dense layers and heads, MTP (NEXTN 3/1/4)
#   WEIGHTS=fp8 ./serve.sh             Qwen's FP8 checkpoint (PLE in unified memory)
#   STRATEGY=dflash2 ./serve.sh        RadixArk's DFlash2 draft
#   DRAFT_VOCAB=0 ./serve.sh           the MTP draft without the short vocabulary (default: ru)
#   ABLATE=1 ./serve.sh                abliterated (Heretic's edit basis, applied as the weights load)
#   PROFILE=1 ./serve.sh               profiler on, for ../bench/profile_decode.py
#
# Then, as for the other servers here (same port, bench/ unchanged):
#   python3 ../bench/perf.py --only decode decode-ru decode-en
set -euo pipefail

. "$(dirname "${BASH_SOURCE[0]}")/config.sh"

need_docker
ref="$(image_ref)"
if ! docker image inspect "$ref" >/dev/null 2>&1; then
  echo "container $ref not here: run $Q4_ROOT/pull.sh first" >&2
  exit 1
fi
[ -n "$IMAGE_DIGEST" ] || echo "warning: no image.lock, running whatever $IMAGE:$IMAGE_TAG is locally (./pull.sh pins it)" >&2
[ -f "$MODEL_DIR/config.json" ] || {
  echo "no checkpoint at $MODEL_DIR (config.json missing); download: see WEIGHTS in $Q4_ROOT/config.sh" >&2
  exit 1; }

case "$STRATEGY" in
  mtp|off) ;;
  dflash2)
    [ "$WEIGHTS" != bf16 ] || { echo "STRATEGY=dflash2: the cookbook's DGX Spark recipe has it for fp8 / nvfp4 only" >&2; exit 2; }
    [ -f "$DRAFT_DIR/config.json" ] || {
      echo "no DFlash2 draft at $DRAFT_DIR: download it, see STRATEGY in $Q4_ROOT/config.sh" >&2; exit 1; } ;;
  *) echo "STRATEGY must be mtp, dflash2 or off, not '$STRATEGY'" >&2; exit 2 ;;
esac

# FP8 weight-only (config.sh, FP8_*): environment for ../patches/sitecustomize.py's hooks.
fp8_env=()
fp8_auto=0
[ "$WEIGHTS_FORMAT" = nvfp4 ] && [ -z "$LORA" ] && fp8_auto=1
[ "$FP8_SIDE" = auto ] && FP8_SIDE=$fp8_auto
if [ "$MOE_BACKEND" = auto ]; then MOE_BACKEND=""; [ "$fp8_auto" = 1 ] && MOE_BACKEND=flashinfer_cutlass; fi
[ "$FP8_HEAD" = auto ] && FP8_HEAD=$([ "$STRATEGY" = mtp ] && echo "$fp8_auto" || echo 0)
[ "$FP8_DFLASH" = auto ] && FP8_DFLASH=$([ "$STRATEGY" = dflash2 ] && echo "$fp8_auto" || echo 0)
for v in FP8_SIDE FP8_HEAD FP8_DFLASH; do
  case "${!v}" in 0|1) ;; *) echo "$v must be 0 or 1, not '${!v}'" >&2; exit 2 ;; esac
done
case "$FP8_SIDE_PREFILL" in marlin|w8a8) ;; *) echo "FP8_SIDE_PREFILL must be marlin or w8a8" >&2; exit 2 ;; esac
if [ "$FP8_HEAD" = 1 ] && [ "$STRATEGY" != mtp ]; then
  echo "FP8_HEAD=1 is for STRATEGY=mtp: the DFlash worker reads lm_head.weight as a BF16 matrix" >&2; exit 2
fi
if [ "$FP8_DFLASH" = 1 ] && [ "$STRATEGY" != dflash2 ]; then
  echo "FP8_DFLASH=1 is for STRATEGY=dflash2" >&2; exit 2
fi
[ "$FP8_SIDE" = 1 ] && fp8_env+=(GB10_FP8_SIDE=1 "GB10_FP8_SIDE_PREFILL=$FP8_SIDE_PREFILL")
[ "$FP8_SIDE" = 1 ] && [ "$FP8_SIDE_PREFILL" = w8a8 ] && fp8_env+=(GB10_FP8_SIDE_PREFILL_ROWS=2048)
[ "$FP8_HEAD" = 1 ] && fp8_env+=(GB10_FP8_TARGET_HEAD=1 GB10_FP8_DRAFT_HEAD=1)
[ "$FP8_DFLASH" = 1 ] && fp8_env+=(GB10_FP8_DFLASH=1)

# SGLang: FlashInfer's GDN decode on SM100+ takes a bfloat16 state only.
if [ "$SSM_DTYPE" != bfloat16 ] && [ "$GDN_DECODE" = flashinfer ]; then
  echo "note: SSM_DTYPE=$SSM_DTYPE: GDN decode on triton (FlashInfer's needs a bfloat16 state)" >&2
  GDN_DECODE=triton
fi

# The cookbook's memory fraction for this weights / strategy pair.
if [ -z "$MEM_FRACTION" ]; then
  case "$WEIGHTS_FORMAT" in
    fp8) MEM_FRACTION=$([ "$STRATEGY" = dflash2 ] && echo 0.65 || echo 0.60) ;;
    nvfp4) MEM_FRACTION=0.65 ;;
    bf16) MEM_FRACTION=0.70 ;;
  esac
fi

# Draft vocabulary: a name, or a file (.json from bench/draft_vocab.py, .npy, .pt).
vocab_file=""
if [ "$DRAFT_VOCAB" = auto ]; then
  if [ "$STRATEGY" != mtp ]; then DRAFT_VOCAB=0
  elif [ -f "$DRAFT_VOCAB_OWN" ]; then DRAFT_VOCAB="$DRAFT_VOCAB_OWN"
  else DRAFT_VOCAB=ru; fi
fi
case "$DRAFT_VOCAB" in
  ''|0) ;;
  ru) vocab_file="$Q4_ROOT/../vllm-flash-ar/src/draft_vocab_ru_65536.npy" ;;
  en) vocab_file="$Q4_ROOT/../models/vocab/qwen3.8-flash-next-draft-vocab-65536.pt" ;;
  *) vocab_file="$DRAFT_VOCAB" ;;
esac
if [ -n "$vocab_file" ]; then
  [ "$STRATEGY" = mtp ] || { echo "DRAFT_VOCAB is for STRATEGY=mtp (SGLang's token map is an EAGLE / NEXTN feature)" >&2; exit 2; }
  [ -f "$vocab_file" ] || { echo "DRAFT_VOCAB: no $vocab_file" >&2; exit 1; }
  vocab_file="$(cd "$(dirname "$vocab_file")" && pwd)/$(basename "$vocab_file")"
  case "$vocab_file" in
    *.json|*.npy|*.pt) ;;
    *) echo "DRAFT_VOCAB: $vocab_file is not a .json, .npy or .pt list" >&2; exit 1 ;;
  esac
fi

# LoRA: LORA -> lora_paths (NAME=DIR), random / zero written below once the
# image and the checks are through.
lora_paths=() lora_gen=()
for item in ${LORA//,/ }; do
  case "$item" in
    0) continue ;;
    random|zero)
      name="$item"
      dir="$CACHE_DIR/lora/$(basename "$MODEL_DIR")-$item-r$LORA_RANDOM_RANK-attn-gdn"
      [ -f "$dir/adapter_config.json" ] || lora_gen+=("$item=$dir") ;;
    *=*) name="${item%%=*}" dir="${item#*=}"
         [ -f "$dir/adapter_config.json" ] || { echo "LORA: no PEFT adapter (adapter_config.json) in $dir" >&2; exit 1; }
         dir="$(cd "$dir" && pwd)" ;;
    *) echo "LORA: '$item' is neither random, zero nor NAME=DIR" >&2; exit 2 ;;
  esac
  case "$name" in ''|*:*|*/*) echo "LORA: bad adapter name '$name' (no ':' or '/')" >&2; exit 2 ;; esac
  lora_paths+=("$name=$dir")
done

# One server at a time.
if pgrep -f "sglang.launch_server" >/dev/null 2>&1; then
  echo "an SGLang server is running: stop it first (sudo systemctl stop gb10-sglang, or Ctrl-C it)" >&2
  exit 1
fi
for c in gb10-vllm-ernie gb10-vllm-ling gb10-vllm-inkling gb10-sglang-inkling gb10-vllm-b12x gb10-sglang-gigachat4 qwen38-flash tfv41-r0 gb10-vllm-dsv41 glm53-flash-tf qwen38-flash-v034; do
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
mem_line=$("$Q4_ROOT/../scripts/mem-prep.sh" "$([ "$MEM_PREP" = 1 ] && echo prep || echo status)" 2>&1 || true)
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

# The random / zero adapters, once per checkpoint, by the container's own python.
for g in "${lora_gen[@]}"; do
  kind="${g%%=*}" out="${g#*=}"
  mkdir -p "$out"
  echo "LORA: writing a $kind rank-$LORA_RANDOM_RANK adapter for $(basename "$MODEL_DIR") into $out"
  docker run --rm --entrypoint python3 \
    -v "$MODEL_DIR:$MODEL_DIR:ro" -v "$Q4_ROOT/../scripts:/gb10-scripts:ro" -v "$out:$out" \
    "$ref" /gb10-scripts/random-lora.py "$MODEL_DIR" "$out" --rank "$LORA_RANDOM_RANK" \
    $([ "$kind" = zero ] && echo --zero) || { rm -rf "$out"; echo "LORA: writing the $kind adapter failed" >&2; exit 1; }
done

# An adapter on gate/up/down projections makes SGLang size LoRA buffers for every
# routed expert of every layer (it reads gate_up_proj + down_proj as a MoE LoRA).
for p in "${lora_paths[@]}"; do
  if grep -q '"gate_proj"\|"up_proj"\|"down_proj"\|_proj\.\(gate\|up\|down\)_proj"\|expert\.\(gate\|up\|down\)_proj"' "${p#*=}/adapter_config.json" 2>/dev/null; then
    echo "LORA: ${p%%=*} targets gate/up/down projections: SGLang then sizes LoRA buffers for all 256 routed" \
      "experts x 40 layers (~4 GB per adapter slot at rank 32; LORA_PER_BATCH=1 or 2 to cap the slots)" >&2
  fi
done

# GDN: transformers / PEFT name the projections in_proj_qkv + in_proj_z, SGLang
# runs one in_proj_qkvz; ../scripts/lora-fuse-gdn.py rewrites such an adapter
# exactly (twice the rank), at each start, into CACHE_DIR/lora/fused/<name>.
for i in "${!lora_paths[@]}"; do
  name="${lora_paths[$i]%%=*}" dir="${lora_paths[$i]#*=}"
  grep -q '"in_proj_qkv"\|"in_proj_z"\|\.in_proj_qkv"' "$dir/adapter_config.json" 2>/dev/null || continue
  out="$CACHE_DIR/lora/fused/$name"
  rm -rf "$out"; mkdir -p "$out"
  docker run --rm --entrypoint python3 \
    -v "$dir:$dir:ro" -v "$Q4_ROOT/../scripts:/gb10-scripts:ro" -v "$out:$out" \
    "$ref" /gb10-scripts/lora-fuse-gdn.py "$dir" "$out" | sed "s|^|LORA $name: |" \
    || { echo "LORA: fusing $name's GDN projections failed" >&2; exit 1; }
  [ -f "$out/adapter_config.json" ] || { echo "LORA: fusing $name's GDN projections failed" >&2; exit 1; }
  lora_paths[i]="$name=$out"
done

envs=(MAX_JOBS=4 HF_HUB_OFFLINE=1)
[ "$ARCH_ENV" = 1 ] && envs+=(TORCH_CUDA_ARCH_LIST=12.1a FLASHINFER_CUDA_ARCH_LIST=12.1a CUTE_DSL_ARCH=sm_121a)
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
[ "$STRATEGY" = dflash2 ] && docker_args+=(-v "$DRAFT_DIR:$DRAFT_DIR:ro")
for p in "${lora_paths[@]}"; do docker_args+=(-v "${p#*=}:${p#*=}:ro"); done
# BF16 maps the PLE table from NVMe: the checkpoint's own directory, so it is writable.
[ "$WEIGHTS" = bf16 ] && [ "$MODEL_RO" = 1 ] && echo "note: WEIGHTS=bf16 maps the PLE table from the model directory; MODEL_RO=0 if the loader writes its cache there" >&2
# ABLATE: the edit basis, checked here; the edit happens as the weights load.
ablate_file=""
case "$ABLATE" in
  ""|0) ;;
  1) ablate_file="$ABLATE_FILE_DEFAULT" ;;
  *) ablate_file="$ABLATE" ;;
esac
if [ -n "$ablate_file" ]; then
  [ -f "$ablate_file" ] || { echo "ABLATE: no edit basis at $ablate_file (download: see ABLATE in $Q4_ROOT/config.sh)" >&2; exit 1; }
  [ "$WEIGHTS_FORMAT" = nvfp4 ] && { echo "ABLATE: not with WEIGHTS=$WEIGHTS (4-bit experts; nvfp4 is the default); WEIGHTS=fp8 or bf16" >&2; exit 2; }
  [[ "$ABLATE_ALPHA" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "ABLATE_ALPHA must be a number, not '$ABLATE_ALPHA'" >&2; exit 2; }
  ablate_file="$(cd "$(dirname "$ablate_file")" && pwd)/$(basename "$ablate_file")"
  docker_args+=(-v "$(dirname "$ablate_file"):$(dirname "$ablate_file"):ro"
                -e "GB10_ABLATE=$ablate_file" -e "GB10_ABLATE_ALPHA=$ABLATE_ALPHA")
fi
patches=()
[ "${#lora_paths[@]}" -gt 0 ] && [ "$LORA_PATCH" = 1 ] && patches+=(sglang_qwen4_lora.py)
[ -n "$ablate_file" ] && patches+=(sglang_qwen4_ablate_hook.py)
[ "$IMAGE_FIX" = 1 ] && [ "$MULTIMODAL" = 1 ] && patches+=(sglang_qwen_image_alias.py)
[ "$GEMV_FIX" = 1 ] && patches+=(sglang_sm12x_gemv_dispatch.py)
[ "${#patches[@]}" -gt 0 ] && docker_args+=(-v "$Q4_ROOT/patches:/gb10-patches:ro" -e "GB10_PATCHES=${patches[*]}")
if [ "${#fp8_env[@]}" -gt 0 ]; then
  # the hooks in ../patches load through its sitecustomize.py, first on PYTHONPATH (below)
  docker_args+=(-v "$Q4_ROOT/../patches:/gb10-native-patches:ro")
  for e in "${fp8_env[@]}"; do docker_args+=(-e "$e"); done
fi
[ -n "$vocab_file" ] && docker_args+=(-v "$(dirname "$vocab_file"):$(dirname "$vocab_file"):ro" -e "GB10_DRAFT_VOCAB=$vocab_file")
if [ "$PROFILE" = 1 ]; then
  mkdir -p "$PROFILE_DIR"
  docker_args+=(-v "$PROFILE_DIR:$PROFILE_DIR")
  if [ -z "$ADMIN_API_KEY" ]; then
    ADMIN_API_KEY=$(head -c 24 /dev/urandom | base64 | tr -d '/+=')
    (umask 077; printf '%s\n' "$ADMIN_API_KEY" > "$CACHE_DIR/admin-api-key")
  fi
fi
docker_args+=(--entrypoint bash)
[ -t 0 ] && [ -t 1 ] && docker_args+=(-it)
for e in "${envs[@]}"; do docker_args+=(-e "$e"); done

# The cookbook's DGX Spark cell, with --served-model-name, --enable-metrics and
# this directory's knobs.
args=(
  serve
  --model-path "$MODEL_DIR"
  --served-model-name "$SERVED_MODEL_NAME"
  --trust-remote-code
  --tp 1
  --mem-fraction-static "$MEM_FRACTION"
  --qsa-indexer-dtype fp8_e4m3
  --linear-attn-prefill-backend "$GDN_PREFILL"
  --linear-attn-decode-backend "$GDN_DECODE"
  --mamba-ssm-dtype "$SSM_DTYPE"
  --enable-metrics
  --host "$HOST" --port "$PORT"
)
[ -n "$MOE_BACKEND" ] && args+=(--moe-runner-backend "$MOE_BACKEND")
case "$WEIGHTS_FORMAT" in
  nvfp4) args+=(--no-ple-offload-embedding) ;;
  bf16) args+=(--ple-offload-backend file) ;;
esac
case "$STRATEGY" in
  mtp) [ -n "$vocab_file" ] && args+=(--speculative-token-map /tmp/gb10-draft-vocab.pt)
       args+=(--speculative-algorithm NEXTN --speculative-num-steps "$MTP_STEPS"
              --speculative-eagle-topk 1 --speculative-num-draft-tokens "$MTP_DRAFT_TOKENS") ;;
  dflash2) args+=(--speculative-algorithm DFLASH --speculative-draft-model-path "$DRAFT_DIR"
                  --speculative-dflash-block-size "$DFLASH_BLOCK" --speculative-draft-kv-cache-dtype bf16
                  --speculative-use-block-verification) ;;
esac
if [ "${#lora_paths[@]}" -gt 0 ]; then
  args+=(--enable-lora --lora-paths "${lora_paths[@]}" --lora-backend "$LORA_BACKEND")
  [ "$LORA_STRICT" = 1 ] && args+=(--lora-strict-loading)
  [ -n "$LORA_MAX_RANK" ] && args+=(--max-lora-rank "$LORA_MAX_RANK")
  [ -n "$LORA_PER_BATCH" ] && args+=(--max-loras-per-batch "$LORA_PER_BATCH")
  # shellcheck disable=SC2086  # a list of module names
  [ -n "$LORA_TARGETS" ] && args+=(--lora-target-modules ${LORA_TARGETS//,/ })
fi
[ "$MULTIMODAL" = 1 ] && args+=(--enable-multimodal)
[ -n "$REASONING_PARSER" ] && args+=(--reasoning-parser "$REASONING_PARSER")
[ -n "$TOOL_CALL_PARSER" ] && args+=(--tool-call-parser "$TOOL_CALL_PARSER")
[ -n "$KV_DTYPE" ] && args+=(--kv-cache-dtype "$KV_DTYPE")
[ -n "$MAX_RUNNING" ] && args+=(--max-running-requests "$MAX_RUNNING")
[ -n "$CONTEXT_LENGTH" ] && args+=(--context-length "$CONTEXT_LENGTH")
[ -n "$PREFILL_DECODE_INTERVAL" ] && [ "$PREFILL_DECODE_INTERVAL" != 0 ] && args+=(--prefill-decode-interval "$PREFILL_DECODE_INTERVAL")
[ -n "$CHUNKED_PREFILL" ] && args+=(--chunked-prefill-size "$CHUNKED_PREFILL")
# sojufx's flags (config.sh)
[ "$REPLAYSSM" = 1 ] && [ "$STRATEGY" != off ] && args+=(--enable-linear-replayssm-spec)
[ -n "$MAMBA_TRACK" ] && args+=(--mamba-track-interval "$MAMBA_TRACK")
[ -n "$CACHE_LEVEL" ] && args+=(--hybrid-cache-checkpoints-level "$CACHE_LEVEL")
[ "$CACHE_REPORT" = 1 ] && args+=(--enable-cache-report)
[ "$SLEEP_ON_IDLE" = 1 ] && args+=(--sleep-on-idle)
[ "$STRICT_THINKING" = 1 ] && args+=(--enable-strict-thinking)
[ -n "$CUDA_GRAPH_BS" ] && args+=(--cuda-graph-max-bs-decode "$CUDA_GRAPH_BS")
[ -n "$API_KEY" ] && args+=(--api-key "$API_KEY")
[ "$PROFILE" = 1 ] && args+=(--admin-api-key "$ADMIN_API_KEY")
# shellcheck disable=SC2206  # EXTRA_ARGS is a flag list, split on purpose
[ -n "$EXTRA_ARGS" ] && args+=($EXTRA_ARGS)

case "$STRATEGY" in
  mtp) spec="MTP (NEXTN $MTP_STEPS/1/$MTP_DRAFT_TOKENS${vocab_file:+, draft vocab $(basename "$vocab_file")})" ;;
  dflash2) spec="DFlash2 (block $DFLASH_BLOCK)" ;;
  *) spec="no draft" ;;
esac
echo "image   $ref"
echo "model   $MODEL_DIR ($WEIGHTS; revision $(head -1 "$MODEL_DIR/.cache/huggingface/download/config.json.metadata" 2>/dev/null || echo unknown))"
echo "serve   $spec, MoE ${MOE_BACKEND:-SGLang default}, mem $MEM_FRACTION, ctx ${CONTEXT_LENGTH:-model default}, running ${MAX_RUNNING:-SGLang default}," \
  "images/video $([ "$MULTIMODAL" = 1 ] && echo on || echo off)"
echo "flags   replayssm $([ "$REPLAYSSM" = 1 ] && [ "$STRATEGY" != off ] && echo on || echo off)," \
  "GDN checkpoints every ${MAMBA_TRACK:-SGLang default} (level ${CACHE_LEVEL:-SGLang default})," \
  "sleep-on-idle $SLEEP_ON_IDLE, strict thinking $STRICT_THINKING, arch env $ARCH_ENV, <image> fix $([ "$IMAGE_FIX" = 1 ] && [ "$MULTIMODAL" = 1 ] && echo on || echo off)," \
  "SM12x GEMV dispatch $GEMV_FIX"
[ "${#fp8_env[@]}" -gt 0 ] && echo "fp8     side layers $FP8_SIDE (prefill $FP8_SIDE_PREFILL), heads $FP8_HEAD, DFlash2 draft $FP8_DFLASH (boot log: \"FP8 side\", \"FP8 head\")"
echo "listen  http://$HOST:$PORT/v1 as \"$SERVED_MODEL_NAME\""
for p in "${lora_paths[@]}"; do echo "lora    \"$SERVED_MODEL_NAME:${p%%=*}\" <- ${p#*=}"; done
[ -n "$ablate_file" ] && echo "ablate  $ablate_file, alpha $ABLATE_ALPHA (log: GB10_ABLATE ... edited N attention writers, M routed experts)"
[ "$PROFILE" = 1 ] && echo "profile traces to $PROFILE_DIR, admin key in $CACHE_DIR/admin-api-key (python3 ../bench/profile_decode.py)"
[ -n "$mem_line" ] && echo "${mem_line#\[*\] }"
echo
# In the container: the patches, the draft vocabulary as SGLang's token map
# (spec_utils.load_token_map: a torch.save'd list), then sglang.
exec docker run "${docker_args[@]}" "$ref" -c \
  'export PYTHONPATH=/gb10-patches${PYTHONPATH:+:$PYTHONPATH}
[ -d /gb10-native-patches ] && export PYTHONPATH=/gb10-native-patches:$PYTHONPATH
for p in $GB10_PATCHES; do out=$(python3 "/gb10-patches/$p") || exit 1; echo "patch $p: $out"; done
if [ -n "$GB10_DRAFT_VOCAB" ]; then
python3 -c "
import json, sys, numpy, torch
p = sys.argv[1]
ids = (json.load(open(p))[\"ids\"] if p.endswith(\".json\") else numpy.load(p).tolist() if p.endswith(\".npy\")
       else torch.load(p, weights_only=True))
ids = sorted({int(i) for i in ids})
torch.save(ids, sys.argv[2])
print(\"draft vocab:\", len(ids), \"ids from\", p)
" "$GB10_DRAFT_VOCAB" /tmp/gb10-draft-vocab.pt || exit 1
fi
exec sglang "$@"' bash "${args[@]}"
