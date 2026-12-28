#!/usr/bin/env bash
# Serve meta-models/Muse-Glimmer-1.5-30B-NVFP4 (dense 30B, Meta's QAD NVFP4,
# 1M context, images and video, tools, reasoning effort per request) on one DGX
# Spark with vLLM in the Muse Glimmer image, the DFlash-2 drafter and LoRA
# adapters on the official weights. In the foreground (Ctrl-C stops it) unless
# DETACH=1. Knobs in config.sh:
#
#   ./pull.sh && ./fetch.sh          once: the image (image.lock), weights, drafter, default LoRA
#   ./serve.sh                       base "muse-glimmer" + LoRA "muse-glimmer-uncensored", DFlash-2
#   LORA_AS_MAIN=1 ./serve.sh        the LoRA answers to "muse-glimmer", the base to "muse-glimmer-base"
#   LORAS=none ./serve.sh            no adapters (the q/k/v + gate fusion comes back)
#   LORAS="a=/models/x,b=/models/y" ./serve.sh
#   LORA_RUNTIME=1 HOST=127.0.0.1 MAX_LORAS=4 LORA_LIBRARY=/models/hooks ./serve.sh
#                                    load / unload adapters while it runs
#   DRAFT=off ./serve.sh             no drafter
#   DRAFTER=diffbot ./serve.sh       Diffbot's drafter (agentic coding, 23 drafts; fetch.sh diffbot)
#   HUMMING=all KV_DTYPE=fp8 ./serve.sh
#   DRAFT_SAMPLE=probabilistic:0.65 ./serve.sh   sampled drafts at 0.65 x the request's temperature
#
# Then, as for the other servers here (same port; reasoning_effort per request):
#   python3 ../bench/perf.py --only decode decode-ru decode-en
#   GB10_MODEL=muse-glimmer-uncensored python3 ../bench/perf.py --only decode
set -euo pipefail

. "$(dirname "${BASH_SOURCE[0]}")/config.sh"

need_docker
ref="$(image_ref)"
if ! docker image inspect "$ref" >/dev/null 2>&1; then
  echo "container $ref not here: run $MG_ROOT/pull.sh first" >&2
  exit 1
fi
[ -n "$IMAGE_DIGEST" ] || echo "warning: no image.lock, running whatever $IMAGE:$IMAGE_TAG is locally (./pull.sh pins it)" >&2
[ -f "$MODEL_DIR/config.json" ] || {
  echo "no checkpoint at $MODEL_DIR (config.json missing): $MG_ROOT/fetch.sh model" >&2; exit 1; }

case "$DRAFT" in
  dflash) [ -f "$DRAFT_DIR/config.json" ] || {
            echo "no drafter at $DRAFT_DIR: $MG_ROOT/fetch.sh $([ "$DRAFTER" = diffbot ] && echo diffbot || echo draft) (or DRAFT=off)" >&2; exit 1; } ;;
  off) ;;
  *) echo "DRAFT must be dflash or off, not '$DRAFT'" >&2; exit 2 ;;
esac
case "$HUMMING" in
  w4a16) kernel_config='{"linear_backend_per_quant":{"nvfp4_w4a16":"humming"}}' ;;
  all)   kernel_config='{"linear_backend_per_quant":{"nvfp4_w4a16":"humming","nvfp4_w4a4":"humming"}}' ;;
  off)   kernel_config='' ;;
  *) echo "HUMMING must be w4a16, all or off, not '$HUMMING'" >&2; exit 2 ;;
esac
case "$DRAFT_SAMPLE" in
  ''|greedy|probabilistic) ;;
  probabilistic:*) [[ "${DRAFT_SAMPLE#probabilistic:}" =~ ^[0-9]*\.?[0-9]+$ ]] || {
                     echo "DRAFT_SAMPLE=probabilistic:S takes a number S, not '${DRAFT_SAMPLE#probabilistic:}'" >&2; exit 2; } ;;
  *) echo "DRAFT_SAMPLE must be empty, greedy, probabilistic or probabilistic:S, not '$DRAFT_SAMPLE'" >&2; exit 2 ;;
esac
case "$KV_DTYPE" in
  auto|fp8) ;;
  *) echo "KV_DTYPE must be auto or fp8, not '$KV_DTYPE' (4-bit KV is unsupported on Spark by the recipe)" >&2; exit 2 ;;
esac

# The adapters: name=directory pairs, each a PEFT LoRA; the rank cap from their configs.
base_name="$MODEL_NAME"
lora_names=() lora_dirs=() max_r=0
if [ -n "$LORAS" ] && [ "$LORAS" != none ]; then
  IFS=',' read -r -a items <<< "$LORAS"
  for it in "${items[@]}"; do
    name="${it%%=*}" dir="${it#*=}"
    if [ "$name" = "$it" ] || [ -z "$name" ] || [ -z "$dir" ]; then
      echo "LORAS: '$it' is not name=directory" >&2; exit 2
    fi
    [[ "$name" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "LORAS: name '$name' takes letters, digits, '.', '_' and '-' only" >&2; exit 2; }
    for n in "${lora_names[@]}"; do [ "$n" != "$name" ] || { echo "LORAS: '$name' twice" >&2; exit 2; }; done
    [ -f "$dir/adapter_config.json" ] && [ -f "$dir/adapter_model.safetensors" ] || {
      echo "LORAS: $dir is not a PEFT adapter (adapter_config.json + adapter_model.safetensors)" >&2
      [ "$dir" = "$LORA_DIR" ] && echo "  the default one: $MG_ROOT/fetch.sh lora (or LORAS=none)" >&2
      exit 1; }
    r=$(python3 -c 'import json, sys; c = json.load(open(sys.argv[1])); print(max([int(c.get("r") or 0)] + [int(v) for v in (c.get("rank_pattern") or {}).values()]))' "$dir/adapter_config.json") || {
      echo "LORAS: cannot read the rank in $dir/adapter_config.json" >&2; exit 1; }
    [ "$r" -gt "$max_r" ] && max_r=$r
    lora_names+=("$name") lora_dirs+=("$(cd "$dir" && pwd)")
  done
  if [ "$LORA_AS_MAIN" = 1 ]; then
    base_name="$MODEL_NAME-base"
    lora_names[0]="$MODEL_NAME"
  fi
  for n in "${lora_names[@]}"; do
    [ "$n" != "$base_name" ] || { echo "LORAS: '$n' is the base model's name too" >&2; exit 2; }
  done
fi
if [ ${#lora_names[@]} -gt 0 ] || [ "$LORA_RUNTIME" = 1 ]; then
  if [ -z "$MAX_LORA_RANK" ]; then
    MAX_LORA_RANK=1
    for v in 1 8 16 32 64 128 256 320 512; do
      if [ "$v" -ge "$max_r" ]; then MAX_LORA_RANK=$v; break; fi
    done
    [ "$LORA_RUNTIME" = 1 ] && [ "$MAX_LORA_RANK" -lt 32 ] && MAX_LORA_RANK=32  # room for what is loaded later
  fi
  [ -n "$MAX_LORAS" ] || MAX_LORAS=$(( ${#lora_names[@]} > 0 ? ${#lora_names[@]} : 1 ))
  if [ "$MAX_LORAS" -lt "${#lora_names[@]}" ]; then
    echo "MAX_LORAS=$MAX_LORAS is fewer than the ${#lora_names[@]} adapters in LORAS" >&2; exit 2
  fi
  if [ "$max_r" -gt "$MAX_LORA_RANK" ]; then
    echo "MAX_LORA_RANK=$MAX_LORA_RANK is below an adapter's rank $max_r" >&2; exit 2
  fi
  # vLLM's check for LoRA with drafts: a step's batch must hold every request's drafts
  if [ "$DRAFT" = dflash ] && [ "$MAX_BATCHED" -lt $(( MAX_SEQS * (SPEC_K + 1) )) ]; then
    echo "MAX_BATCHED=$MAX_BATCHED is below MAX_SEQS x (SPEC_K + 1) = $(( MAX_SEQS * (SPEC_K + 1) )), which vLLM wants with LoRA" >&2; exit 2
  fi
fi

mem_line=$("$MG_ROOT/../scripts/mem-prep.sh" "$([ "$MEM_PREP" = 1 ] && echo prep || echo status)" 2>&1 || true)
if [ -z "$MIN_FREE_GIB" ]; then
  MIN_FREE_GIB=$(awk -v u="$GMU" '/^MemTotal:/ { printf "%d", u * $2 / 1048576 + 6 }' /proc/meminfo)
fi
avail_gib=$(awk '/^MemAvailable:/ { printf "%d", $2 / 1048576 }' /proc/meminfo)
if [ "$avail_gib" -lt "$MIN_FREE_GIB" ]; then
  echo "only $avail_gib GiB available (MIN_FREE_GIB=$MIN_FREE_GIB: GMU $GMU of the memory + 6): something else holds memory" >&2
  ps -eo pid,rss,args --sort=-rss | awk 'NR > 1 && NR <= 6 {
    printf "  pid %-8s %6.1f GiB  %s\n", $1, $2 / 1048576, substr($0, index($0, $3), 90) }' >&2
  exit 1
fi

mkdir -p "$CACHE_DIR"/{cache,triton}
envs=(HF_HUB_OFFLINE=1)
[ "$LORA_RUNTIME" = 1 ] && envs+=(VLLM_ALLOW_RUNTIME_LORA_UPDATING=True)
read -r -a extra_env <<< "$EXTRA_ENV"
for e in "${extra_env[@]}"; do
  for i in "${!envs[@]}"; do
    [ "${envs[$i]%%=*}" = "${e%%=*}" ] && unset 'envs[i]'
  done
  envs+=("$e")
done

docker_args=(--name "$CONTAINER_NAME" --init
  --gpus all --ipc host --network host --shm-size 16g
  --ulimit memlock=-1 --ulimit stack=67108864
  --stop-timeout 30
  -v "$MODEL_DIR:$MODEL_DIR:ro"
  -v "$CACHE_DIR/cache:/root/.cache"
  -v "$CACHE_DIR/triton:/root/.triton"
  --entrypoint vllm)
if [ "$DETACH" = 1 ]; then
  docker_args=(-d --restart unless-stopped "${docker_args[@]}")
else
  docker_args=(--rm "${docker_args[@]}")
  [ -t 0 ] && [ -t 1 ] && docker_args+=(-it)
fi
[ "$DRAFT" = dflash ] && docker_args+=(-v "$DRAFT_DIR:$DRAFT_DIR:ro")
for d in "${lora_dirs[@]}"; do docker_args+=(-v "$d:$d:ro"); done
IFS=',' read -r -a library <<< "$LORA_LIBRARY"
for d in "${library[@]}"; do [ -n "$d" ] && docker_args+=(-v "$d:$d:ro"); done
for e in "${envs[@]}"; do docker_args+=(-e "$e"); done

args=(serve "$MODEL_DIR"
  --served-model-name "$base_name"
  --host "$HOST" --port "$PORT"
  --generation-config auto
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-seqs "$MAX_SEQS"
  --max-num-batched-tokens "$MAX_BATCHED"
  --gpu-memory-utilization "$GMU"
  --enable-auto-tool-choice --tool-call-parser muse_glimmer
  --reasoning-parser muse_glimmer)
[ -n "$kernel_config" ] && args+=(--kernel-config "$kernel_config")
[ "$KV_DTYPE" = fp8 ] && args+=(--kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window)
[ "$LANGUAGE_ONLY" = 1 ] && args+=(--language-model-only)
[ "$NO_VIDEO" = 1 ] && [ "$LANGUAGE_ONLY" != 1 ] && args+=(--limit-mm-per-prompt '{"video":0}')
[ -n "$ATTN_BACKEND" ] && args+=(--attention-backend "$ATTN_BACKEND")
if [ "$DRAFT" = dflash ]; then
  spec=$(python3 -c '
import json, sys
c = {"method": "dflash", "model": sys.argv[1], "num_speculative_tokens": int(sys.argv[2])}
if sys.argv[3]:
    c["num_speculative_tokens_per_batch_size"] = json.loads(sys.argv[3])
method, _, scale = sys.argv[4].partition(":")
if method:
    c["draft_sample_method"] = method
if scale:
    c["draft_temperature_scale"] = float(scale)
print(json.dumps(c, separators=(",", ":")))' "$DRAFT_DIR" "$SPEC_K" "$SPEC_SCHEDULE" "$DRAFT_SAMPLE") || {
    echo "SPEC_SCHEDULE is not JSON: $SPEC_SCHEDULE" >&2; exit 2; }
  args+=(--speculative-config "$spec")
fi
if [ ${#lora_names[@]} -gt 0 ] || [ "$LORA_RUNTIME" = 1 ]; then
  args+=(--enable-lora --max-lora-rank "$MAX_LORA_RANK" --max-loras "$MAX_LORAS")
  if [ ${#lora_names[@]} -gt 0 ]; then
    args+=(--lora-modules)
    for i in "${!lora_names[@]}"; do args+=("${lora_names[$i]}=${lora_dirs[$i]}"); done
  fi
fi
[ -n "$API_KEY" ] && args+=(--api-key "$API_KEY")
[ -n "$COMPILATION_CONFIG" ] && args+=(--compilation-config "$COMPILATION_CONFIG")
[ "$TEMPLATE_DATE" = 1 ] || args+=(--default-chat-template-kwargs '{"current_date":""}')  # config.sh
read -r -a extra_args <<< "$EXTRA_ARGS"
args+=("${extra_args[@]}")

[ -n "$mem_line" ] && echo "${mem_line#\[*\] }"
echo "Muse Glimmer 1.5 NVFP4: $base_name; drafter $DRAFT$([ "$DRAFT" = dflash ] && echo " $DRAFTER ($SPEC_K, schedule ${SPEC_SCHEDULE:-none})");" \
  "Humming $HUMMING; KV $KV_DTYPE; GMU $GMU; :$PORT"
if [ ${#lora_names[@]} -gt 0 ]; then
  for i in "${!lora_names[@]}"; do echo "  LoRA ${lora_names[$i]} = ${lora_dirs[$i]}"; done
  echo "  (rank cap $MAX_LORA_RANK, $MAX_LORAS slots$([ "$LORA_RUNTIME" = 1 ] && echo ", runtime loading on"))"
fi
if [ "$DETACH" = 1 ]; then
  docker run "${docker_args[@]}" "$ref" "${args[@]}" >/dev/null
  echo "started in the background: docker logs -f $CONTAINER_NAME; stop: docker rm -f $CONTAINER_NAME"
else
  exec docker run "${docker_args[@]}" "$ref" "${args[@]}"
fi
