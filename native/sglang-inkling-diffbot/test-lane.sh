#!/usr/bin/env bash
# serve.sh and fetch.sh against stand-ins (no GPU, no Docker, no Diffbot code): a
# fake Diffbot checkout whose recipe/serve.sh records the environment it gets and,
# as theirs does, calls docker (image inspect, rm -f, run with the port on BIND and
# a bash -c container script that runs the DFlash2 script, then the server); fake
# base weights; stubs for docker, pgrep, curl and hf. Checks what serve.sh hands
# their script, the command it runs (the port on HOST, the thinking patch, the
# effort, EXTRA_ARGS, a key masked), the refusals, and fetch.sh's hard-linked base.
#   ./test-lane.sh
# shellcheck disable=SC2319  # check takes the status of the test before it
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
T="$(mktemp -d)"
trap 'python3 -c "import shutil, sys; shutil.rmtree(sys.argv[1], ignore_errors=True)" "$T"' EXIT
fails=0
check() { if [ "$2" = 0 ]; then echo "ok   $1"; else echo "FAIL $1"; fails=$((fails + 1)); fi; }

DB="$T/diffbot"; mkdir -p "$DB/recipe/profiles" "$DB/drafter" "$DB/drafter-mix"
echo x > "$DB/drafter/model.safetensors"; echo y > "$DB/drafter-mix/Inkling-2-Mini-DFlash2-mix.safetensors"
echo 'IMAGE=lmsysorg/sglang@sha256:ef MEM=0.82 SPEC=dflash2 bash @STACK@/launch.sh' > "$DB/recipe/profiles/agentic.row"
echo 'IMAGE=lmsysorg/sglang@sha256:ef MEM=0.82 CTX=1048576 bash @STACK@/launch.sh' > "$DB/recipe/profiles/long.row"
cat > "$DB/recipe/serve.sh" <<'EOF'
set -euo pipefail
for v in BIND PORT NAME MODEL_DIR PROFILE CACHE_DIR CHECK_BASE WAIT MEM API_KEY; do echo "$v=${!v-<unset>}"; done > "$STUB/theirs.env"
[ -z "${STUB_FAIL:-}" ] || { echo "[serve] ERROR: checkout differs from SHA256SUMS" >&2; exit 1; }
[ "$BIND" = 127.0.0.1 ] || [ -n "${API_KEY:-}" ] || { echo "[serve] ERROR: set API_KEY too" >&2; exit 1; }
echo "[serve] profile $PROFILE, container $NAME"
docker image inspect lmsysorg/sglang@sha256:ef >/dev/null
docker rm -f "$NAME" >/dev/null 2>&1 || true
s='mkdir -p /root/.cache/dflash2-logs
               python3 -I /draft-script/sglang_inkling_dflash2.py && exec python3 "$@"'
[ -z "${STUB_ODD:-}" ] || s='exec python3 "$@"'
exec docker run --pull=never -d --name "$NAME" --gpus all -p "${BIND:-127.0.0.1}:$PORT:30000" \
  -v "$MODEL_DIR":/model:ro -e INKLING_X='a b' --entrypoint bash lmsysorg/sglang@sha256:ef -c "$s" dflash2 \
  -m sglang.launch_server --model-path /model --mem-fraction-static "${MEM:-0.82}" ${API_KEY:+--api-key "$API_KEY"} --enable-metrics
EOF
BD="$T/base"; mkdir -p "$BD"; echo '{}' > "$BD/config.json"; echo w > "$BD/model-00001-of-00001.safetensors"
B="$T/bin"; mkdir -p "$B"
cat > "$B/docker" <<'EOF'
#!/usr/bin/env bash
echo "docker $*" >> "$STUB/docker.log"
case "$1" in
  info) exit 0 ;;
  container) [ -n "${STUB_OWN:-}" ] ;;
  ps) [ -n "${STUB_PS:-}" ] && echo "$STUB_PS"; exit 0 ;;
  run) shift; printf '%s\0' "$@" > "$STUB/run.argv"; exit 0 ;;
  *) exit 0 ;;
esac
EOF
printf '#!/bin/sh\nexit 1\n' > "$B/pgrep"
printf '#!/bin/sh\necho 000\n' > "$B/curl"
chmod +x "$B/docker" "$B/pgrep" "$B/curl"

run() {  # run [VAR=value ...]: serve.sh with the stand-ins; output in $T/out
  rm -f "$T/theirs.env" "$T/docker.log" "$T/run.argv"
  env PATH="$B:$PATH" STUB="$T" DIFFBOT_DIR="$DB" BASE_DIR="$BD" CACHE_DIR="$T/cache" \
    MEM_PREP=0 MIN_FREE_GIB=0 DETACH=1 "$@" "$HERE/serve.sh" > "$T/out" 2>&1
}
got() { grep "^$1=" "$T/theirs.env" 2>/dev/null | cut -d= -f2-; }
argv() { [ -f "$T/run.argv" ] && tr '\0' '\n' < "$T/run.argv"; }   # the command serve.sh started, one argument a line
has() { argv | grep -qxF -- "$1"; }
after() { argv | grep -A1 -xF -- "$1" | sed -n 2p; }
script() { python3 -c 'import sys; a = open(sys.argv[1], "rb").read().split(b"\0"); print(a[a.index(b"-c") + 1].decode())' "$T/run.argv"; }
PATCHED='python3 -I /draft-script/sglang_inkling_dflash2.py && python3 -I /gb10-patches/sglang_inkling_thinking.py && exec python3 "$@"'
PATCH="$(cd "$HERE/../sglang-inkling/patches" && pwd)/sglang_inkling_thinking.py"

run; rc=$?
[ "$rc" = 0 ] && [ "$(got BIND)" = 127.0.0.1 ] && [ "$(got WAIT)" = 0 ] && [ "$(got MODEL_DIR)" = "$BD" ] &&
  [ "$(got PROFILE)" = agentic ] && [ "$(got CHECK_BASE)" = 1 ] && [ "$(got MEM)" = "<unset>" ] && [ "$(got PORT)" = 8888 ] &&
  [ "$(got NAME)" = gb10-sglang-inkling-diffbot ] && [ "$(got CACHE_DIR)" = "$T/cache" ]
check "their serve.sh: 127.0.0.1 (so it does not refuse), no wait, the base folder, agentic, their check, the row's MEM" $?
[ "$(after -p)" = "0.0.0.0:8888:30000" ] && ! has --api-key && has 'INKLING_X=a b' && [ "$(after --mem-fraction-static)" = 0.82 ] &&
  [ "$(argv | tail -1)" = --enable-metrics ] && [ "$(argv | head -1)" = --pull=never ]
check "the command: their arguments as they are (one with a space too), the port on every address, no key" $?
[ "$(argv | grep REASONING)" = "SGLANG_INKLING_DEFAULT_REASONING_EFFORT=0.7" ] &&
  has "$PATCH:/gb10-patches/sglang_inkling_thinking.py:ro" && script | grep -qxF -- "               $PATCHED" &&
  [ "$(script | head -1)" = "mkdir -p /root/.cache/dflash2-logs" ]
check "the thinking patch: mounted, run after their DFlash2 script and before the server; effort medium = 0.7" $?
grep -q "^\[serve\] profile agentic" "$T/out" && grep -q "inkling-2-mini, MEM 0.82" "$T/out" && ! grep -q 0000shim "$T/out" &&
  grep -q "docker image inspect lmsysorg/sglang@sha256:ef" "$T/docker.log"
check "their lines shown; the image checked with the real docker" $?
run PATCH_THINKING=0 REASONING_EFFORT=; ! has "$PATCH:/gb10-patches/sglang_inkling_thinking.py:ro" && ! argv | grep -q REASONING &&
  script | grep -qxF -- '               python3 -I /draft-script/sglang_inkling_dflash2.py && exec python3 "$@"'
check "PATCH_THINKING=0, REASONING_EFFORT empty: their container script as it is" $?
run REASONING_EFFORT=none; [ "$(argv | grep REASONING)" = "SGLANG_INKLING_DEFAULT_REASONING_EFFORT=0.0" ]
check "REASONING_EFFORT=none: 0.0" $?
run REASONING_EFFORT=lots; rc=$?; [ "$rc" = 2 ] && [ ! -f "$T/theirs.env" ]
check "a bad REASONING_EFFORT refused" $?
run PROFILE=long MEM=0.6 CHECK_BASE=0; [ "$(got PROFILE)" = long ] && [ "$(got MEM)" = 0.6 ] && [ "$(got CHECK_BASE)" = 0 ] &&
  [ "$(after --mem-fraction-static)" = 0.6 ] && grep -q "MEM 0.6" "$T/out"
check "PROFILE=long, MEM=0.6, CHECK_BASE=0 reach their script" $?
run PROFILE=short; rc=$?; [ "$rc" = 2 ] && [ ! -f "$T/theirs.env" ]
check "an unknown PROFILE refused" $?
run EXTRA_ARGS="--prefill-decode-interval 1"; [ "$(argv | tail -3 | tr '\n' ' ')" = "--enable-metrics --prefill-decode-interval 1 " ]
check "EXTRA_ARGS after their flags" $?
run DRY_RUN=1 HOST=127.0.0.1 API_KEY=sekret; rc=$?
[ "$rc" = 0 ] && [ "$(got API_KEY)" = sekret ] && [ ! -f "$T/run.argv" ] && grep -qF -- '--api-key \*\*\*' "$T/out" &&
  ! grep -q sekret "$T/out" && grep -q -- "-p 127.0.0.1:8888:30000" "$T/out" && [ ! -f "$T/docker.log" ]
check "DRY_RUN=1: the command printed with the key masked, nothing run" $?
run API_KEY=sekret; [ "$(after --api-key)" = sekret ]
check "API_KEY: the key goes to the server" $?
run STUB_ODD=1; rc=$?; [ "$rc" = 1 ] && grep -q "does not know" "$T/out" && [ ! -f "$T/run.argv" ]
check "a container script without the DFlash2 line refused (their launcher changed)" $?
run STUB_ODD=1 PATCH_THINKING=0; [ -f "$T/run.argv" ]
check "... and runs without the patch" $?
run STUB_FAIL=1; rc=$?; [ "$rc" = 1 ] && grep -q "differs from SHA256SUMS" "$T/out" && [ ! -f "$T/run.argv" ]
check "their refusal shown, nothing run" $?
run DIFFBOT_DIR="$T/none"; rc=$?; [ "$rc" = 1 ] && grep -q "fetch.sh repo" "$T/out"
check "no checkout: points to fetch.sh repo" $?
run BASE_DIR="$T/none"; rc=$?; [ "$rc" = 1 ] && grep -q "fetch.sh base" "$T/out"
check "no base weights: points to fetch.sh base" $?
run STUB_PS=gb10-vllm-ling; rc=$?; [ "$rc" = 1 ] && grep -q "one model server at a time" "$T/out" && [ ! -f "$T/theirs.env" ]
check "another model server refused" $?
run STUB_OWN=1; grep -q "docker rm -f gb10-sglang-inkling-diffbot" "$T/docker.log" && [ -f "$T/run.argv" ]
check "an earlier start of this server removed first" $?
run MIN_FREE_GIB=100000; rc=$?; [ "$rc" = 1 ] && grep -q "GiB available" "$T/out" && [ ! -f "$T/theirs.env" ]
check "too little memory refused" $?
run DETACH=0; grep -q "docker logs -f gb10-sglang-inkling-diffbot" "$T/docker.log"
check "in the foreground: follows the container's log" $?

# fetch.sh base: hard links to our folder, their config.json, their list checked
OB="$T/ours"; mkdir -p "$OB/tiktoken"
for f in model-00001-of-00001.safetensors mtp.safetensors tokenizer.json tiktoken/tokenizer.model; do echo "$f" > "$OB/$f"; done
echo '{"dtype": "bfloat16"}' > "$OB/config.json"
cat > "$B/hf" <<'EOF'
#!/usr/bin/env bash
echo "hf $*" >> "$STUB/hf.log"
dir=; while [ $# -gt 0 ]; do [ "$1" = --local-dir ] && dir=$2; shift; done
echo '{}' > "$dir/config.json"
EOF
chmod +x "$B/hf"
sums="$DB/recipe/base-1fb4134b.sha256"
(cd "$OB" && sha256sum model-00001-of-00001.safetensors mtp.safetensors tokenizer.json tiktoken/tokenizer.model) > "$sums"
echo "$(echo '{}' | sha256sum | cut -c1-64)  config.json" >> "$sums"
fetch() { rm -f "$T/hf.log"; env PATH="$B:$PATH" STUB="$T" DIFFBOT_DIR="$DB" OUR_BASE_DIR="$OB" BASE_DIR="$T/linked" "$@" "$HERE/fetch.sh" base > "$T/out" 2>&1; }
fetch; rc=$?
[ "$rc" = 0 ] && [ "$(stat -c %i "$OB/model-00001-of-00001.safetensors")" = "$(stat -c %i "$T/linked/model-00001-of-00001.safetensors")" ] &&
  [ "$(stat -c %i "$OB/tiktoken/tokenizer.model")" = "$(stat -c %i "$T/linked/tiktoken/tokenizer.model")" ] &&
  [ "$(cat "$T/linked/config.json")" = '{}' ] && [ "$(cat "$OB/config.json")" = '{"dtype": "bfloat16"}' ] &&
  grep -q "hf download thinkingmachines/Inkling-2-Mini config.json --revision 1fb4134b9a74f9681054f4ef82e4bf1f458a2337" "$T/hf.log" &&
  grep -q "no extra disk" "$T/out" && [ -z "$(find "$T/linked" -name '.config.*')" ]
check "fetch.sh base: hard links to ours, 1fb4134b's config.json beside them, ours untouched" $?
fetch; rc=$?; [ "$rc" = 0 ] && [ "$(cat "$OB/config.json")" = '{"dtype": "bfloat16"}' ]
check "fetch.sh base again: ours still untouched" $?
echo z >> "$OB/mtp.safetensors"; fetch; rc=$?; [ "$rc" = 1 ] && grep -q "differs from" "$T/out"
check "fetch.sh base: a file unlike their list refused" $?
fetch OUR_BASE_DIR="$T/none"; grep -q -- "--local-dir $T/linked$" "$T/hf.log"
check "fetch.sh base without our folder: a download" $?

if [ "$fails" = 0 ]; then echo "test-lane: all ok"; else echo "test-lane: $fails failed"; exit 1; fi
