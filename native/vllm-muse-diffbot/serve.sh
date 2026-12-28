#!/usr/bin/env bash
# Start Diffbot's Muse Glimmer stack the way the other servers here start:
# http://HOST:8888/v1, model "muse-glimmer", no key unless API_KEY is set, memory
# prepared, in the foreground (Ctrl-C stops it) unless DETACH=1.
#
#   ./fetch.sh                       once: Diffbot's stack + drafter, Meta's BF16 and NVFP4
#   ./serve.sh                       config.sh: their drafter and draft trees, 1M context, 16 requests
#   DRAFTER=meta ./serve.sh          Meta's drafter in their stack (./fetch.sh draft)
#   LORAS=uncensored,hooks ./serve.sh   (or LORAS=name=/dir,...; config.sh)
#                                    adapters through vLLM's LoRA, models "muse-glimmer-uncensored"
#                                    and "hooks" (./fetch.sh lora; ~22% slower prompts)
#   DRY_RUN=1 ./serve.sh             the docker command, a key masked; nothing starts
#
# Their recipe/dgx-spark/serve.sh builds the docker command (it checks the folders, the
# drafter and its own settings); this script takes it from their DRY_RUN and starts it,
# without the --api-key their script always adds when API_KEY is empty.
# Then, as for the other servers: python3 ../bench/perf.py
# The first start compiles their kernels (about a minute) and takes 5-7 minutes in all.
set -euo pipefail

. "$(dirname "${BASH_SOURCE[0]}")/config.sh"

theirs="$DIFFBOT_DIR/recipe/dgx-spark/serve.sh"
[ -f "$theirs" ] && [ -f "$DIFFBOT_DIR/drafter/config.json" ] || {
  echo "no Diffbot stack at $DIFFBOT_DIR (recipe/dgx-spark/serve.sh, drafter/): $DB_ROOT/fetch.sh stack" >&2; exit 1; }
for w in bf16 nvfp4; do
  if [ "$w" = bf16 ]; then repo=$BF16_REPO; else repo=$NVFP4_REPO; fi
  dir="$MODELS_DIR/${repo##*/}"
  [ -f "$dir/config.json" ] && [ -f "$dir/model.safetensors.index.json" ] || {
    echo "no $repo at $dir: $DB_ROOT/fetch.sh $w" >&2; exit 1; }
done
[ -f "$DRAFT_DIR/config.json" ] || {
  echo "no drafter at $DRAFT_DIR (DRAFTER=$DRAFTER)$([ "$DRAFTER" = meta ] && echo ": $DB_ROOT/fetch.sh draft")" >&2; exit 1; }

# No date in the prompt's first tokens (config.sh); their script splits EXTRA_ARGS on spaces
[ "$TEMPLATE_DATE" = 1 ] || EXTRA_ARGS="${EXTRA_ARGS:+$EXTRA_ARGS }--default-chat-template-kwargs {\"current_date\":\"\"}"

# Adapters: checked here, copied under CACHE_DIR/loras/ below (mounted as /root/.cache in theirs)
lora_names=(); lora_dirs=()
if [ -n "$LORAS" ]; then
  IFS=, read -r -a pairs <<< "$LORAS"
  for pair in "${pairs[@]}"; do
    case "$pair" in  # the short names of config.sh
      uncensored) pair="muse-glimmer-uncensored=$UNCENSORED_DIR" ;;
      hooks) pair="hooks=$HOOKS_DIR" ;;
    esac
    name="${pair%%=*}"; dir="${pair#*=}"
    [[ "$pair" == *=* && "$name" =~ ^[A-Za-z0-9._-]+$ && -n "$dir" ]] || {
      echo "LORAS takes uncensored, hooks or name=directory, comma-separated: '$pair'" >&2; exit 2; }
    [ "$name" != "$SERVED" ] || { echo "an adapter cannot be called $SERVED (the base model)" >&2; exit 2; }
    [ -f "$dir/adapter_config.json" ] && ls "$dir"/adapter_model.* >/dev/null 2>&1 || {
      echo "no PEFT adapter at $dir (adapter_config.json, adapter_model.*)$([ "$dir" = "$UNCENSORED_DIR" ] && echo ": $DB_ROOT/fetch.sh lora")" >&2; exit 1; }
    for f in "$dir"/adapter_config.json "$dir"/adapter_model.*; do
      [ -r "$f" ] || {
        echo "$f is not readable by $(id -un): written as root by a training container (before" \
          "../vllm-muse-glimmer/train/run.sh handed its output back): sudo chown -R $(id -un): $dir" >&2; exit 1; }
    done
    lora_names+=("$name"); lora_dirs+=("$dir")
  done
  max_r=$(python3 -c 'import json, sys; print(max(int(json.load(open(d + "/adapter_config.json"))["r"]) for d in sys.argv[1:]))' "${lora_dirs[@]}")
  cap=1; for c in 1 8 16 32 64 128 256 320 512; do cap=$c; [ "$c" -ge "$max_r" ] && break; done
  [ "$cap" -ge "$max_r" ] || { echo "an adapter's rank $max_r is above vLLM's 512" >&2; exit 2; }
  lora_args="--enable-lora --max-lora-rank $cap --max-loras ${#lora_names[@]} --lora-modules"
  for n in "${lora_names[@]}"; do lora_args+=" $n=/root/.cache/loras/$n"; done
  EXTRA_ARGS="${EXTRA_ARGS:+$EXTRA_ARGS }$lora_args"
  # vLLM wraps each LoRA layer: the base layer goes inside, and attribute reads pass through to
  # it. Their pieces that work on the FFN and attention linears below go past that wrapper, so
  # they are off by default (each can still be set from the shell):
  # - last-layer skip (n85) finds layer 51's FFN by module identity and stops the start
  #   ("0 W4A4 entries"); the head skip goes with it (their notes: both off together);
  # - joined norm + FFN (n87) keys gate_up by identity (KeyError at arm) and hands packed 4-bit
  #   codes to the layer; the qkv pack (n107) and the 4-over-6 packer (pack46) need it;
  # - SiLU + down (SILU_FP4) and the joined gate_up (GU_FP4) call their kernels by the layer's key,
  #   which reads through the wrapper: the LoRA of gate_up/down would be skipped on prompts;
  # - the wide down kernel (DOWN_WIDE) needs SILU_FP4.
  # Left on: the two precisions themselves, which run inside the base layer's own forward.
  export G15_SKIP51="${G15_SKIP51:-0}" G15_SKIPHEAD="${G15_SKIPHEAD:-0}" \
    G15_NORM_PACK="${G15_NORM_PACK:-0}" G15_ATT_PACK="${G15_ATT_PACK-}" G15_PACK46="${G15_PACK46-}" \
    G15_SILU_FP4="${G15_SILU_FP4:-0}" G15_GU_FP4="${G15_GU_FP4:-0}" G15_DOWN_WIDE="${G15_DOWN_WIDE:-0}"
fi

if [ "${DRY_RUN:-0}" != 1 ]; then
  command -v docker >/dev/null && docker info >/dev/null 2>&1 || {
    echo "docker is not usable by $(id -un)" >&2; exit 1; }
  # one pool of memory: an earlier start of this server goes, any other model server refuses
  if docker container inspect "$NAME" >/dev/null 2>&1; then docker rm -f "$NAME" >/dev/null; fi
  for c in $(docker ps --format '{{.Names}}' 2>/dev/null); do
    case "$c" in gb10-*|qwen38-flash*|tfv41-*|glm53-*|muse-glimmer*)
      echo "container $c runs: one model server at a time (docker stop $c)" >&2; exit 1 ;; esac
  done
  if pgrep -f "sglang.launch_server|vllm serve|specforge train" >/dev/null 2>&1; then
    echo "a model server or a training run is up: one at a time" >&2; exit 1
  fi
  [ "$MEM_PREP" = 1 ] && { "$DB_ROOT/../scripts/mem-prep.sh" prep || true; }
  util="$UTIL"
  if [ -z "$MIN_FREE_GIB" ]; then
    MIN_FREE_GIB=$(awk -v u="$util" '/^MemTotal:/ { printf "%d", u * $2 / 1048576 + 6 }' /proc/meminfo)
  fi
  avail_gib=$(awk '/^MemAvailable:/ { printf "%d", $2 / 1048576 }' /proc/meminfo)
  if [ "$avail_gib" -lt "$MIN_FREE_GIB" ]; then
    echo "only $avail_gib GiB available (MIN_FREE_GIB=$MIN_FREE_GIB: UTIL $util of the memory + 6)" >&2; exit 1
  fi
fi

# Their command, as their DRY_RUN prints it (bash-quoted words, the key masked)
line=$(MODELS_DIR="$MODELS_DIR" API_KEY=masked PORT="$PORT" BIND="$HOST" SERVED="$SERVED" NAME="$NAME" \
  CACHE_DIR="$CACHE_DIR" UTIL="$UTIL" MAX_LEN="$MAX_LEN" MAX_SEQS="$MAX_SEQS" DRAFTER="$DRAFT_DIR" \
  NUM_SPEC="$NUM_SPEC" EXTRA_ARGS="${EXTRA_ARGS:-}" DRY_RUN=1 bash "$theirs") || exit $?
eval "words=($line)"
cmd=(); shown=(); image=; keyed=0; i=0
while [ $i -lt ${#words[@]} ]; do
  w="${words[$i]}"
  if [ "$w" = --api-key ]; then
    keyed=1; i=$((i + 2))
    [ -z "$API_KEY" ] || { cmd+=(--api-key "$API_KEY"); shown+=(--api-key '***'); }
    continue
  fi
  [ "$w" != --entrypoint ] || image="${words[$((i + 2))]:-}"
  cmd+=("$w"); shown+=("$w"); i=$((i + 1))
done
[ "${words[0]:-}" = docker ] && [ "${words[1]:-}" = run ] && [ "$keyed" = 1 ] && [ -n "$image" ] || {
  echo "their serve.sh printed a command this script does not know (revision $DIFFBOT_REVISION?):" >&2
  echo "$line" >&2; exit 1; }
if [ "${DRY_RUN:-0}" = 1 ]; then printf '%q ' "${shown[@]}"; echo; exit 0; fi

mkdir -p "$CACHE_DIR"
if [ ${#lora_names[@]} -gt 0 ]; then
  python3 -c 'import shutil, sys; shutil.rmtree(sys.argv[1], ignore_errors=True)' "$CACHE_DIR/loras"
  for i in "${!lora_names[@]}"; do
    mkdir -p "$CACHE_DIR/loras/${lora_names[$i]}"
    cp -L "${lora_dirs[$i]}"/adapter_config.json "${lora_dirs[$i]}"/adapter_model.* "$CACHE_DIR/loras/${lora_names[$i]}/"
  done
  echo "LoRA (vLLM's): ${lora_names[*]}, rank cap $cap; their fused prompt kernels off"
fi
docker image inspect "$image" >/dev/null 2>&1 || docker pull "$image"
"${cmd[@]}" >/dev/null
echo "Diffbot's Muse Glimmer stack: http://$HOST:$PORT/v1, model $SERVED, drafter $DRAFTER, UTIL $UTIL"
if [ -n "$API_KEY" ]; then
  echo "  every request needs the key: export GB10_API_KEY=<your API_KEY> for ../bench"
else
  echo "  no key (API_KEY empty); HOST=$HOST"
fi
echo "  vLLM's log says port 8000: the container's, mapped to $PORT. The first start compiles kernels."
[ "$DETACH" = 1 ] && { echo "background: docker logs -f $NAME; stop: docker rm -f $NAME"; exit 0; }
trap 'echo; echo "stopping $NAME"; docker stop -t 30 "$NAME" >/dev/null 2>&1 || true; docker rm -f "$NAME" >/dev/null 2>&1 || true' INT TERM
docker logs -f "$NAME"
