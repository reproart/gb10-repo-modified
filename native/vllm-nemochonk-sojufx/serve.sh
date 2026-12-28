#!/usr/bin/env bash
# Start sojufx's Mistral 5 Nano recipe the way the other servers here start:
# http://HOST:8888/v1, model "nemochonk-nano" (as ../vllm-nemochonk), no key unless
# API_KEY is set, memory prepared, in the foreground (Ctrl-C stops it) unless DETACH=1.
#
#   ./fetch.sh                       once: his recipe, his checkpoint, the image (~20-30 min)
#   ./serve.sh                       his defaults: 4 requests, 1M context, MEMORY 0.83
#   TRUNK=mixed ./serve.sh           his settings pass through (config.sh lists them)
#   DRY_RUN=1 ./serve.sh             the docker command, a key masked; nothing starts
#
# His start.sh builds the server's `docker run` from his settings. Here it runs with a
# stand-in for docker on PATH: its other docker calls (the one-time 2-bit head screen
# build) go to the real docker, the server's `docker run -d` is recorded. This script
# then publishes the port on HOST instead of 127.0.0.1, serves SERVED instead of
# "nemochonk", drops his restart policy unless DETACH=1, and runs it.
# Then, as for the other servers: python3 ../bench/perf.py
set -euo pipefail

. "$(dirname "${BASH_SOURCE[0]}")/config.sh"

recipe_ok || { echo "no recipe at ${RECIPE_COMMIT:0:12} in $RECIPE_DIR (or its files changed): $NS_ROOT/fetch.sh recipe" >&2; exit 1; }
[ -f "$MODEL_DIR/params.json" ] && [ -f "$MODEL_DIR/tekken.json" ] || {
  echo "no checkpoint at $MODEL_DIR (params.json, tekken.json): $NS_ROOT/fetch.sh weights" >&2; exit 1; }
[[ "$MEMORY" =~ ^0?\.[0-9]+$ ]] || { echo "MEMORY is a fraction like 0.83, not '$MEMORY'" >&2; exit 2; }
real_docker=$(command -v docker || true)

if [ "${DRY_RUN:-0}" != 1 ]; then
  [ -n "$real_docker" ] && docker info >/dev/null 2>&1 || { echo "docker is not usable by $(id -un)" >&2; exit 1; }
  docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "no image $IMAGE: $NS_ROOT/fetch.sh image" >&2; exit 1; }
  # one pool of memory: an earlier start of this server goes, any other model server refuses
  if docker container inspect "$NAME" >/dev/null 2>&1; then docker rm -f "$NAME" >/dev/null; fi
  for c in $(docker ps --format '{{.Names}}' 2>/dev/null); do
    case "$c" in gb10-*|nemochonk*|inkling2-*|qwen38-flash*|tfv41-*|glm53-*|muse-glimmer*)
      echo "container $c runs: one model server at a time (docker stop $c)" >&2; exit 1 ;; esac
  done
  if pgrep -f "sglang.launch_server|vllm serve|specforge train" >/dev/null 2>&1; then
    echo "a model server or a training run is up: one at a time" >&2; exit 1
  fi
  if [ "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/v1/models" 2>/dev/null)" != 000 ]; then
    echo "something already serves :$PORT" >&2; exit 1
  fi
  [ "$MEM_PREP" = 1 ] && { "$NS_ROOT/../scripts/mem-prep.sh" prep || true; }
  if [ -z "$MIN_FREE_GIB" ]; then
    MIN_FREE_GIB=$(awk -v u="$MEMORY" '/^MemTotal:/ { printf "%d", u * $2 / 1048576 + 4 }' /proc/meminfo)
  fi
  avail_gib=$(awk '/^MemAvailable:/ { printf "%d", $2 / 1048576 }' /proc/meminfo)
  if [ "$avail_gib" -lt "$MIN_FREE_GIB" ]; then
    echo "only $avail_gib GiB available (MIN_FREE_GIB=$MIN_FREE_GIB: MEMORY $MEMORY of the memory + 4)" >&2; exit 1
  fi
fi

# His command, recorded by a stand-in for docker
shim=$(mktemp -d)
trap 'python3 -c "import shutil, sys; shutil.rmtree(sys.argv[1], ignore_errors=True)" "$shim"' EXIT
cat > "$shim/docker" <<'SHIM'
#!/usr/bin/env bash
# the server's `docker run -d --name NAME`: its arguments recorded, NUL-separated; any other
# call goes to the real docker (nothing at all under DRY_RUN)
if [ "${1:-}" = run ] && [ "${2:-}" = -d ] && [ "${3:-}" = --name ]; then
  shift; printf '%s\0' "$@" > "$GB10_SHIM_ARGV"; echo 0000shim; exit 0
fi
[ "${GB10_SHIM_DRY:-0}" = 1 ] && exit 0
exec "$GB10_REAL_DOCKER" "$@"
SHIM
chmod +x "$shim/docker"
mkdir -p "$RECIPE_STATE"
pass=()
[ -n "$API_KEY" ] && pass+=(--api-key "$API_KEY")
# shellcheck disable=SC2206  # EXTRA_ARGS is a flag list, split on purpose
[ -n "$EXTRA_ARGS" ] && pass+=($EXTRA_ARGS)
env PATH="$shim:$PATH" GB10_SHIM_ARGV="$shim/argv" GB10_REAL_DOCKER="$real_docker" GB10_SHIM_DRY="${DRY_RUN:-0}" \
  MODEL_DIR="$MODEL_DIR" STATE_DIR="$RECIPE_STATE" IMAGE="$IMAGE" NAME="$NAME" PORT="$PORT" MEMORY="$MEMORY" \
  bash "$RECIPE_DIR/start.sh" "${pass[@]}" > "$shim/out" 2>&1 || { cat "$shim/out" >&2; exit 1; }
grep -v -e '^0000shim$' -e '^started ' "$shim/out" || true
odd() { echo "his start.sh ran a docker command this script does not know (commit $RECIPE_COMMIT?): $1" >&2; exit 1; }
[ -s "$shim/argv" ] || odd "no docker run -d --name"
mapfile -d '' -t words < "$shim/argv"

# The port on HOST, the model name, the restart policy, a key masked when shown
cmd=(); shown=(); ports=0; names=0; i=0
while [ $i -lt ${#words[@]} ]; do
  w="${words[$i]}"; nxt="${words[$((i + 1))]:-}"
  if [ "$w" = -p ] && [ "$nxt" = "127.0.0.1:$PORT:8000" ]; then
    cmd+=(-p "$HOST:$PORT:8000"); shown+=(-p "$HOST:$PORT:8000"); ports=$((ports + 1)); i=$((i + 2)); continue
  fi
  if [ "$w" = --served-model-name ]; then
    cmd+=("$w" "$SERVED"); shown+=("$w" "$SERVED"); names=$((names + 1)); i=$((i + 2)); continue
  fi
  if [ "$w" = --restart ] && [ "$DETACH" != 1 ]; then i=$((i + 2)); continue; fi
  if [ "$w" = --api-key ]; then cmd+=("$w" "$nxt"); shown+=("$w" '***'); i=$((i + 2)); continue; fi
  cmd+=("$w"); shown+=("$w"); i=$((i + 1))
done
[ "$ports" = 1 ] || odd "not one -p 127.0.0.1:$PORT:8000"
[ "$names" = 1 ] || odd "not one --served-model-name"
if [ "${DRY_RUN:-0}" = 1 ]; then printf '%q ' docker run "${shown[@]}"; echo; exit 0; fi

docker run "${cmd[@]}" >/dev/null
echo "sojufx's Mistral 5 Nano recipe: http://$HOST:$PORT/v1, model $SERVED, MEMORY $MEMORY, ${SEQS:-4} requests at once"
if [ -n "$API_KEY" ]; then
  echo "  every request needs the key: export GB10_API_KEY=<your API_KEY> for ../bench"
else
  echo "  no key (API_KEY empty); HOST=$HOST"
fi
echo "  vLLM's log says port 8000: the container's, mapped to $PORT. The first start takes 5-10 minutes."
[ "$DETACH" = 1 ] && { echo "background, restarted after a reboot: docker logs -f $NAME; stop: docker rm -f $NAME"; exit 0; }
trap 'echo; echo "stopping $NAME"; docker stop -t 30 "$NAME" >/dev/null 2>&1 || true; docker rm -f "$NAME" >/dev/null 2>&1 || true' INT TERM
docker logs -f "$NAME"
