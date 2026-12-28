#!/usr/bin/env bash
# Start Diffbot's Inkling-2-Mini recipe the way the other servers here start:
# http://HOST:8888/v1, model "inkling-2-mini", no key unless API_KEY is set, memory
# prepared, the thinking switch of ../sglang-inkling, in the foreground (Ctrl-C
# stops it) unless DETACH=1.
#
#   ./fetch.sh                       once: their repository, the base weights at 1fb4134b
#   ./serve.sh                       PROFILE=agentic: 262K context, t5a drafter, MEM 0.82
#   PROFILE=long ./serve.sh          1M context and image input
#   MEM=0.6 ./serve.sh               less memory for SGLang (a smaller KV pool)
#   DRY_RUN=1 ./serve.sh             the docker command, a key masked; nothing starts
#
# Their recipe/serve.sh checks the checkout, the base weights and the drafter pins
# and hands the profile's row, unchanged, to their stack's launcher, which runs
# `docker run`. Here it runs with a stand-in for docker on PATH that records that
# command; this script then publishes the port on HOST instead of 127.0.0.1, adds
# the thinking patch and EXTRA_ARGS, and runs it with the real docker.
# Then, as for the other servers: python3 ../bench/perf.py
set -euo pipefail

. "$(dirname "${BASH_SOURCE[0]}")/config.sh"

theirs="$DIFFBOT_DIR/recipe/serve.sh"
[ -f "$theirs" ] && [ -f "$DIFFBOT_DIR/drafter/model.safetensors" ] &&
  [ -f "$DIFFBOT_DIR/drafter-mix/Inkling-2-Mini-DFlash2-mix.safetensors" ] || {
  echo "no Diffbot recipe at $DIFFBOT_DIR (recipe/serve.sh, drafter/, drafter-mix/): $IDB_ROOT/fetch.sh repo" >&2; exit 1; }
[ -f "$BASE_DIR/config.json" ] && [ -f "$BASE_DIR/model-00001-of-00001.safetensors" ] || {
  echo "no base weights at $BASE_DIR: $IDB_ROOT/fetch.sh base" >&2; exit 1; }
row="$DIFFBOT_DIR/recipe/profiles/$PROFILE.row"
[ -f "$row" ] || { echo "PROFILE is agentic or long (their recipe/profiles/), not '$PROFILE'" >&2; exit 2; }
mem="${MEM:-$(grep -o ' MEM=[0-9.]*' "$row" | head -1 | cut -d= -f2)}"
[[ "$mem" =~ ^0?\.[0-9]+$ ]] || { echo "MEM is a fraction like 0.82, not '$mem'" >&2; exit 2; }

# REASONING_EFFORT as a number (SGLang's env takes only numbers), as ../sglang-inkling
effort_number() {
  case "$1" in
    none) echo 0.0 ;; minimal) echo 0.1 ;; low) echo 0.2 ;; medium) echo 0.7 ;;
    high) echo 0.9 ;; xhigh|max) echo 0.99 ;;
    *) [[ "$1" =~ ^0(\.[0-9]+)?$ ]] || { echo "REASONING_EFFORT must be a name or a number in [0, 0.99], not '$1'" >&2; return 2; }
       echo "$1" ;;
  esac
}
effort=
[ -z "$REASONING_EFFORT" ] || effort=$(effort_number "$REASONING_EFFORT") || exit 2
patch="$(cd "$IDB_ROOT/.." && pwd)/sglang-inkling/patches/sglang_inkling_thinking.py"
case "$PATCH_THINKING" in
  1) [ -f "$patch" ] || { echo "no $patch" >&2; exit 1; } ;;
  0) ;;
  *) echo "PATCH_THINKING is 0 or 1, not '$PATCH_THINKING'" >&2; exit 2 ;;
esac

if [ "${DRY_RUN:-0}" != 1 ]; then
  command -v docker >/dev/null && docker info >/dev/null 2>&1 || {
    echo "docker is not usable by $(id -un)" >&2; exit 1; }
  # one pool of memory: an earlier start of this server goes, any other model server refuses
  if docker container inspect "$NAME" >/dev/null 2>&1; then docker rm -f "$NAME" >/dev/null; fi
  for c in $(docker ps --format '{{.Names}}' 2>/dev/null); do
    case "$c" in gb10-*|inkling2-*|qwen38-flash*|tfv41-*|glm53-*|muse-glimmer*)
      echo "container $c runs: one model server at a time (docker stop $c)" >&2; exit 1 ;; esac
  done
  if pgrep -f "sglang.launch_server|vllm serve|specforge train" >/dev/null 2>&1; then
    echo "a model server or a training run is up: one at a time" >&2; exit 1
  fi
  if [ "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/v1/models" 2>/dev/null)" != 000 ]; then
    echo "something already serves :$PORT" >&2; exit 1
  fi
  [ "$MEM_PREP" = 1 ] && { "$IDB_ROOT/../scripts/mem-prep.sh" prep || true; }
  if [ -z "$MIN_FREE_GIB" ]; then
    MIN_FREE_GIB=$(awk -v u="$mem" '/^MemTotal:/ { printf "%d", u * $2 / 1048576 + 4 }' /proc/meminfo)
  fi
  avail_gib=$(awk '/^MemAvailable:/ { printf "%d", $2 / 1048576 }' /proc/meminfo)
  if [ "$avail_gib" -lt "$MIN_FREE_GIB" ]; then
    echo "only $avail_gib GiB available (MIN_FREE_GIB=$MIN_FREE_GIB: MEM $mem of the memory + 4)" >&2; exit 1
  fi
fi

# Their command, recorded by a stand-in for docker (their own DRY_RUN test does the same)
shim=$(mktemp -d)
trap 'python3 -c "import shutil, sys; shutil.rmtree(sys.argv[1], ignore_errors=True)" "$shim"' EXIT
cat > "$shim/docker" <<'SHIM'
#!/usr/bin/env bash
# records `docker run`'s arguments, NUL-separated; every other call succeeds and does nothing
if [ "${1:-}" = run ]; then shift; printf '%s\0' "$@" > "$GB10_SHIM_ARGV"; echo 0000shim; fi
exit 0
SHIM
chmod +x "$shim/docker"
MEM_ARG=(); [ -n "$MEM" ] && MEM_ARG=(MEM="$MEM")
env PATH="$shim:$PATH" GB10_SHIM_ARGV="$shim/argv" WAIT=0 BIND=127.0.0.1 PORT="$PORT" NAME="$NAME" \
  MODEL_DIR="$BASE_DIR" PROFILE="$PROFILE" CACHE_DIR="$CACHE_DIR" CHECK_BASE="$CHECK_BASE" API_KEY="$API_KEY" \
  "${MEM_ARG[@]}" bash "$theirs" > "$shim/out" 2>&1 || { cat "$shim/out" >&2; exit 1; }
grep -v '^0000shim$' "$shim/out" || true
odd() { echo "their recipe ran a docker command this script does not know (revision $DIFFBOT_REVISION?): $1" >&2; exit 1; }
[ -s "$shim/argv" ] || odd "no docker run"
mapfile -d '' -t words < "$shim/argv"

# The port on HOST; the thinking patch and the default effort; EXTRA_ARGS at the end
cmd=(); shown=(); image=; ports=0; i=0
# shellcheck disable=SC2016  # their container script's own "$@"
dflash='python3 -I /draft-script/sglang_inkling_dflash2.py && exec python3 "$@"'
# shellcheck disable=SC2016
with_patch='python3 -I /draft-script/sglang_inkling_dflash2.py && python3 -I /gb10-patches/sglang_inkling_thinking.py && exec python3 "$@"'
while [ $i -lt ${#words[@]} ]; do
  w="${words[$i]}"
  if [ "$w" = -p ] && [ "${words[$((i + 1))]:-}" = "127.0.0.1:$PORT:30000" ]; then
    cmd+=(-p "$HOST:$PORT:30000"); shown+=(-p "$HOST:$PORT:30000"); ports=$((ports + 1)); i=$((i + 2)); continue
  fi
  if [ "$w" = --api-key ]; then
    cmd+=(--api-key "${words[$((i + 1))]:-}"); shown+=(--api-key '***'); i=$((i + 2)); continue
  fi
  if [ "$w" = --entrypoint ]; then
    [ "${words[$((i + 1))]:-}" = bash ] && [ "${words[$((i + 3))]:-}" = -c ] || odd "--entrypoint ${words[$((i + 1))]:-}"
    image="${words[$((i + 2))]}"; script="${words[$((i + 4))]:-}"
    add=()
    [ -n "$effort" ] && add+=(-e "SGLANG_INKLING_DEFAULT_REASONING_EFFORT=$effort")
    if [ "$PATCH_THINKING" = 1 ]; then
      [ "$(grep -oF -- "$dflash" <<< "$script" | wc -l)" = 1 ] || odd "its container script does not start the server after the DFlash2 script"
      # (prefix + our line + suffix: bash 5.2 reads & in a ${x/a/b} replacement as the match)
      script="${script%%"$dflash"*}$with_patch${script#*"$dflash"}"
      add+=(-v "$patch:/gb10-patches/sglang_inkling_thinking.py:ro")
    fi
    cmd+=("${add[@]}" --entrypoint bash "$image" -c "$script"); shown+=("${add[@]}" --entrypoint bash "$image" -c "$script")
    i=$((i + 5)); continue
  fi
  cmd+=("$w"); shown+=("$w"); i=$((i + 1))
done
[ "$ports" = 1 ] || odd "not one -p 127.0.0.1:$PORT:30000"
[ -n "$image" ] || odd "no --entrypoint bash IMAGE -c"
# shellcheck disable=SC2206  # EXTRA_ARGS is a flag list, split on purpose
[ -n "$EXTRA_ARGS" ] && { extra=($EXTRA_ARGS); cmd+=("${extra[@]}"); shown+=("${extra[@]}"); }
if [ "${DRY_RUN:-0}" = 1 ]; then printf '%q ' docker run "${shown[@]}"; echo; exit 0; fi

docker image inspect "$image" >/dev/null 2>&1 || docker pull "$image"
docker run "${cmd[@]}" >/dev/null
echo "Diffbot's Inkling-2-Mini recipe ($PROFILE): http://$HOST:$PORT/v1, model inkling-2-mini, MEM $mem"
echo "  effort default ${REASONING_EFFORT:-0.9}$([ "$PATCH_THINKING" = 1 ] && echo ", enable_thinking=false -> none (patch)")"
if [ -n "$API_KEY" ]; then
  echo "  every request needs the key: export GB10_API_KEY=<your API_KEY> for ../bench"
else
  echo "  no key (API_KEY empty); HOST=$HOST"
fi
echo "  SGLang's log says port 30000: the container's, mapped to $PORT. The first start compiles kernels (15-25 min)."
[ "$DETACH" = 1 ] && { echo "background: docker logs -f $NAME; stop: docker rm -f $NAME"; exit 0; }
trap 'echo; echo "stopping $NAME"; docker stop -t 30 "$NAME" >/dev/null 2>&1 || true; docker rm -f "$NAME" >/dev/null 2>&1 || true' INT TERM
docker logs -f "$NAME"
