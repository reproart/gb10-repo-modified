#!/usr/bin/env bash
# serve.sh and fetch.sh against stand-ins (no GPU, no Docker, none of sojufx's code):
# a fake recipe (a git repository) whose start.sh, as his does, builds the head screen
# once with `docker run --rm` and starts the server with `docker run -d --name` on
# 127.0.0.1:PORT:8000 as "nemochonk" with --restart unless-stopped, its own arguments
# appended; fake weights; stubs for docker, pgrep, curl and hf. Checks the command
# serve.sh runs (the port on HOST, the model name, the restart policy, a key, EXTRA_ARGS),
# that his other docker calls reach the real docker, the refusals, and fetch.sh.
#   ./test-lane.sh
# shellcheck disable=SC2319  # check takes the status of the test before it
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
T="$(mktemp -d)"
trap 'python3 -c "import shutil, sys; shutil.rmtree(sys.argv[1], ignore_errors=True)" "$T"' EXIT
fails=0
check() { if [ "$2" = 0 ]; then echo "ok   $1"; else echo "FAIL $1"; fails=$((fails + 1)); fi; }

R="$T/upstream"; mkdir -p "$R"
cat > "$R/start.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for v in MODEL_DIR STATE_DIR IMAGE NAME PORT MEMORY TRUNK; do echo "$v=${!v-<unset>}"; done > "$STUB/theirs.env"
[ -z "${STUB_FAIL:-}" ] || { echo "TRUNK must be nvfp4, mixed or fp8" >&2; exit 1; }
if [[ ! -s $STATE_DIR/q2-head-g64-v1.pt ]]; then
  echo "building the 2-bit head screen in $STATE_DIR (one time, ~1-2 minutes)"
  docker run --rm --gpus all -v "$MODEL_DIR:/model:ro" -v "$STATE_DIR:/out" --entrypoint python "$IMAGE" make_q2_head.py /model /out/q2-head-g64-v1.pt
fi
name=nemochonk; [ -z "${STUB_ODD:-}" ] || name=
docker run -d --name "$NAME" --restart unless-stopped --gpus all -e "NEMO_TRUNK=${TRUNK:-nvfp4}" -e 'X=a b' \
  -p "127.0.0.1:$PORT:8000" -v "$MODEL_DIR:/model:ro" "$IMAGE" serve /model --port 8000 ${name:+--served-model-name $name} \
  --gpu-memory-utilization "${MEMORY:-0.83}" --max-num-seqs "${SEQS:-4}" "$@"
echo "started $NAME on 127.0.0.1:$PORT"
EOF
cat > "$R/build.sh" <<'EOF'
#!/usr/bin/env bash
echo "build TAG=$TAG in $PWD" >> "$STUB/build.log"; mkdir -p engine; touch engine/x
EOF
printf 'engine/\nstate/\n' > "$R/.gitignore"
git -C "$R" init -q && git -C "$R" add -A && git -C "$R" -c user.email=t@t -c user.name=t commit -qm stub
C=$(git -C "$R" rev-parse HEAD)
RD="$T/recipe"; git clone -q "$R" "$RD"
MD="$T/model"; mkdir -p "$MD"; echo '{}' > "$MD/params.json"; echo '{}' > "$MD/tekken.json"
B="$T/bin"; mkdir -p "$B"
cat > "$B/docker" <<'EOF'
#!/usr/bin/env bash
echo "docker $*" >> "$STUB/docker.log"
case "$1" in
  info) [ "${2:-}" = -f ] && echo "$STUB"; exit 0 ;;
  image) [ -z "${STUB_NOIMAGE:-}" ] ;;
  container) [ -n "${STUB_OWN:-}" ] ;;
  ps) [ -n "${STUB_PS:-}" ] && echo "$STUB_PS"; exit 0 ;;
  run) shift; [ "$1" = --rm ] && { echo "q2" >> "$STUB/q2.log"; exit 0; }; printf '%s\0' "$@" > "$STUB/run.argv"; exit 0 ;;
  *) exit 0 ;;
esac
EOF
printf '#!/bin/sh\nexit 1\n' > "$B/pgrep"
printf '#!/bin/sh\necho 000\n' > "$B/curl"
printf '#!/bin/sh\necho "hf $*" >> "$STUB/hf.log"\n' > "$B/hf"
chmod +x "$B/docker" "$B/pgrep" "$B/curl" "$B/hf"

run() {  # run [VAR=value ...]: serve.sh with the stand-ins; output in $T/out
  rm -f "$T/theirs.env" "$T/docker.log" "$T/run.argv" "$T/q2.log"
  env PATH="$B:$PATH" STUB="$T" RECIPE_DIR="$RD" RECIPE_COMMIT="$C" RECIPE_STATE="$T/state" MODEL_DIR="$MD" \
    MEM_PREP=0 MIN_FREE_GIB=0 DETACH=1 "$@" "$HERE/serve.sh" > "$T/out" 2>&1
}
got() { grep "^$1=" "$T/theirs.env" 2>/dev/null | cut -d= -f2-; }
argv() { [ -f "$T/run.argv" ] && tr '\0' '\n' < "$T/run.argv"; }
has() { argv | grep -qxF -- "$1"; }
after() { argv | grep -A1 -xF -- "$1" | sed -n 2p; }

run; rc=$?
[ "$rc" = 0 ] && [ "$(got MODEL_DIR)" = "$MD" ] && [ "$(got STATE_DIR)" = "$T/state" ] && [ "$(got PORT)" = 8888 ] &&
  [ "$(got NAME)" = gb10-vllm-nemochonk-sojufx ] && [ "$(got IMAGE)" = "gb10-nemochonk-sojufx:${C:0:8}" ] && [ "$(got MEMORY)" = 0.83 ]
check "his start.sh: the checkpoint, the state folder, port 8888, our container name, the commit's image, MEMORY 0.83" $?
[ "$(argv | head -3 | tr '\n' ' ')" = "-d --name gb10-vllm-nemochonk-sojufx " ] && [ "$(after -p)" = "0.0.0.0:8888:8000" ] &&
  [ "$(after --served-model-name)" = nemochonk-nano ] && has 'X=a b' && [ "$(after --restart)" = unless-stopped ] &&
  [ "$(argv | tail -1)" = 4 ] && ! has --api-key
check "the command: his arguments as they are, the port on every address, model nemochonk-nano, no key" $?
[ "$(cat "$T/q2.log" 2>/dev/null)" = q2 ] && ! grep -q 0000shim "$T/out" && grep -q "building the 2-bit head screen" "$T/out"
check "his head-screen build reaches the real docker; his lines shown" $?
mkdir -p "$T/state"; echo x > "$T/state/q2-head-g64-v1.pt"; run; [ ! -f "$T/q2.log" ] && [ -f "$T/run.argv" ]
check "... once: not again with the screen built" $?
run DETACH=0; ! has --restart && grep -q "docker logs -f gb10-vllm-nemochonk-sojufx" "$T/docker.log"
check "in the foreground: no restart policy (never up beside another server after a reboot), follows the log" $?
run API_KEY=sekret EXTRA_ARGS="--max-log-len 100" HOST=127.0.0.1 SERVED=nano TRUNK=mixed
[ "$(after --api-key)" = sekret ] && [ "$(argv | tail -2 | tr '\n' ' ')" = "--max-log-len 100 " ] &&
  [ "$(after -p)" = "127.0.0.1:8888:8000" ] && [ "$(after --served-model-name)" = nano ] && [ "$(got TRUNK)" = mixed ]
check "API_KEY, EXTRA_ARGS after his flags, HOST, SERVED; his TRUNK passes through" $?
rm -f "$T/state/q2-head-g64-v1.pt"
run DRY_RUN=1 API_KEY=sekret; rc=$?
[ "$rc" = 0 ] && [ ! -f "$T/run.argv" ] && [ ! -f "$T/q2.log" ] && [ ! -f "$T/docker.log" ] &&
  grep -qF -- '--api-key \*\*\*' "$T/out" && ! grep -q sekret "$T/out" && grep -qF -- "-p 0.0.0.0:8888:8000" "$T/out"
check "DRY_RUN=1: the command printed with the key masked; no docker call at all" $?
run STUB_ODD=1; rc=$?; [ "$rc" = 1 ] && grep -q "does not know" "$T/out" && [ ! -f "$T/run.argv" ]
check "a command without --served-model-name refused" $?
run PORT=9000; rc=$?; [ "$rc" = 0 ] && [ "$(after -p)" = "0.0.0.0:9000:8000" ]
check "PORT=9000: his 127.0.0.1:9000 published on every address" $?
run STUB_FAIL=1; rc=$?; [ "$rc" = 1 ] && grep -q "TRUNK must be" "$T/out" && [ ! -f "$T/run.argv" ]
check "his refusal shown, nothing run" $?
run RECIPE_COMMIT=0000000000000000000000000000000000000000; rc=$?; [ "$rc" = 1 ] && grep -q "fetch.sh recipe" "$T/out"
check "a recipe at another commit: points to fetch.sh recipe" $?
echo junk >> "$RD/start.sh"; run; rc=$?; [ "$rc" = 1 ] && grep -q "files changed" "$T/out"; git -C "$RD" checkout -q start.sh
check "a recipe with changed files refused" $?
run MODEL_DIR="$T/none"; rc=$?; [ "$rc" = 1 ] && grep -q "fetch.sh weights" "$T/out"
check "no checkpoint: points to fetch.sh weights" $?
run STUB_NOIMAGE=1; rc=$?; [ "$rc" = 1 ] && grep -q "fetch.sh image" "$T/out"
check "no image: points to fetch.sh image" $?
run MEMORY=lots; rc=$?; [ "$rc" = 2 ]
check "a bad MEMORY refused" $?
run STUB_PS=gb10-sglang-inkling-diffbot; rc=$?; [ "$rc" = 1 ] && grep -q "one model server at a time" "$T/out" && [ ! -f "$T/theirs.env" ]
check "another model server refused" $?
run STUB_OWN=1; grep -q "docker rm -f gb10-vllm-nemochonk-sojufx" "$T/docker.log" && [ -f "$T/run.argv" ]
check "an earlier start of this server removed first" $?
run MIN_FREE_GIB=100000; rc=$?; [ "$rc" = 1 ] && grep -q "GiB available" "$T/out"
check "too little memory refused" $?

# fetch.sh
fetch() {  # fetch WHAT [VAR=value ...]
  local what=$1; shift; rm -f "$T/hf.log" "$T/build.log" "$T/docker.log"
  env PATH="$B:$PATH" STUB="$T" RECIPE_URL="$R" RECIPE_DIR="$T/fetched" RECIPE_COMMIT="$C" WORK_DIR="$T/work" \
    MODEL_DIR="$T/w/m" MIN_DISK_WEIGHTS=0 MIN_DISK_IMAGE=0 "$@" "$HERE/fetch.sh" "$what" > "$T/out" 2>&1; }
fetch recipe; rc=$?; [ "$rc" = 0 ] && [ "$(git -C "$T/fetched" rev-parse HEAD)" = "$C" ]
check "fetch.sh recipe: cloned at the pinned commit" $?
fetch weights; grep -q "hf download sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4 --revision 7978c891eb53152bd3b0c45b94b46752d81ba2b2 --local-dir $T/w/m" "$T/hf.log"
check "fetch.sh weights: his checkpoint at the pinned revision" $?
fetch weights MIN_DISK_WEIGHTS=100000000; rc=$?; [ "$rc" = 1 ] && grep -q "needs ~100000000 GB free" "$T/out" && [ ! -f "$T/hf.log" ]
check "fetch.sh weights: refused with too little disk" $?
fetch image STUB_NOIMAGE=1; rc=$?; [ "$rc" = 0 ] && grep -q "build TAG=gb10-nemochonk-sojufx:${C:0:8} in $T/fetched" "$T/build.log"
check "fetch.sh image: his build.sh in the recipe, tagged by the commit (engine/ is ignored by his .gitignore)" $?
fetch image; [ ! -f "$T/build.log" ] && grep -q "is there already" "$T/out"
check "fetch.sh image: an image already built is kept" $?
fetch image STUB_NOIMAGE=1 MIN_DISK_IMAGE=100000000; rc=$?; [ "$rc" = 1 ] && grep -q "image build needs" "$T/out" && [ ! -f "$T/build.log" ]
check "fetch.sh image: refused with too little disk" $?
fetch image RECIPE_DIR="$T/none"; rc=$?; [ "$rc" = 1 ] && grep -q "fetch.sh recipe" "$T/out"
check "fetch.sh image without the recipe: points to fetch.sh recipe" $?

if [ "$fails" = 0 ]; then echo "test-lane: all ok"; else echo "test-lane: $fails failed"; exit 1; fi
