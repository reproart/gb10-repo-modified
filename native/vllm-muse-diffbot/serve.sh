#!/usr/bin/env bash
# Start Diffbot's Muse Glimmer stack (their recipe/dgx-spark/serve.sh) the way the
# other servers here start: http://HOST:8888/v1, model "muse-glimmer", a bearer key,
# memory prepared, in the foreground (Ctrl-C stops it) unless DETACH=1.
#
#   ./fetch.sh                       once: Diffbot's stack + drafter, Meta's BF16 and NVFP4
#   ./serve.sh                       their defaults: 23 drafts and draft trees, 1M context, 16 requests
#   NUM_SPEC=15 DRAFTER=/models/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant ./serve.sh
#                                    Meta's drafter in their stack
#   DRY_RUN=1 ./serve.sh             their docker command, the key masked; nothing starts
#
# Then, as for the other servers (the key from the line serve.sh prints):
#   export GB10_API_KEY=$(cat ~/.config/gb10/muse-diffbot.key)
#   python3 ../bench/perf.py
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
  util="${UTIL:-0.70}"
  if [ -z "$MIN_FREE_GIB" ]; then
    MIN_FREE_GIB=$(awk -v u="$util" '/^MemTotal:/ { printf "%d", u * $2 / 1048576 + 6 }' /proc/meminfo)
  fi
  avail_gib=$(awk '/^MemAvailable:/ { printf "%d", $2 / 1048576 }' /proc/meminfo)
  if [ "$avail_gib" -lt "$MIN_FREE_GIB" ]; then
    echo "only $avail_gib GiB available (MIN_FREE_GIB=$MIN_FREE_GIB: UTIL $util of the memory + 6)" >&2; exit 1
  fi
fi

if [ -z "${API_KEY:-}" ]; then
  if [ ! -s "$KEY_FILE" ]; then
    mkdir -p "$(dirname "$KEY_FILE")"
    (umask 077; od -An -N16 -tx1 /dev/urandom | tr -d ' \n' > "$KEY_FILE")
  fi
  API_KEY="$(cat "$KEY_FILE")"
  key_hint="export GB10_API_KEY=\$(cat $KEY_FILE)"
else
  key_hint="export GB10_API_KEY=<your API_KEY>"
fi

mkdir -p "$CACHE_DIR"
MODELS_DIR="$MODELS_DIR" API_KEY="$API_KEY" PORT="$PORT" BIND="$HOST" SERVED="$SERVED" NAME="$NAME" \
  CACHE_DIR="$CACHE_DIR" REPLACE=1 bash "$theirs"
[ "${DRY_RUN:-0}" = 1 ] && exit 0
echo "Diffbot's Muse Glimmer stack: http://$HOST:$PORT/v1, model $SERVED; for ../bench: $key_hint"
echo "  every request needs the key (Authorization: Bearer ...); vLLM's log says port 8000: the container's, mapped to $PORT"
[ "$DETACH" = 1 ] && { echo "background: docker logs -f $NAME; stop: docker rm -f $NAME"; exit 0; }
trap 'echo; echo "stopping $NAME"; docker stop -t 30 "$NAME" >/dev/null 2>&1 || true; docker rm -f "$NAME" >/dev/null 2>&1 || true' INT TERM
docker logs -f "$NAME"
