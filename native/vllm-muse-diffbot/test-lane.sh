#!/usr/bin/env bash
# serve.sh against stand-ins (no GPU, no Docker, no Diffbot code): a fake Diffbot
# folder whose recipe/dgx-spark/serve.sh records the environment it gets, fake
# model folders, stubs for docker and pgrep. Checks what serve.sh hands their
# script (port 8888, muse-glimmer, a key kept mode 600, our container name,
# REPLACE=1, their own settings passed through), the refusals (a missing stack /
# checkpoint with the fetch.sh line, another model server, too little memory) and
# the foreground / DRY_RUN paths.
#   ./test-lane.sh
# shellcheck disable=SC2319  # check takes the status of the test before it
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
T="$(mktemp -d)"
trap 'python3 -c "import shutil, sys; shutil.rmtree(sys.argv[1], ignore_errors=True)" "$T"' EXIT
fails=0
check() { if [ "$2" = 0 ]; then echo "ok   $1"; else echo "FAIL $1"; fails=$((fails + 1)); fi; }

DB="$T/diffbot"; mkdir -p "$DB/recipe/dgx-spark" "$DB/drafter"; echo '{}' > "$DB/drafter/config.json"
cat > "$DB/recipe/dgx-spark/serve.sh" <<'EOF'
for v in MODELS_DIR API_KEY PORT BIND SERVED NAME CACHE_DIR REPLACE UTIL NUM_SPEC DRY_RUN EXTRA_ARGS G15_SKIP51 G15_SKIPHEAD G15_NORM_PACK G15_ATT_PACK G15_PACK46 G15_SILU_FP4 G15_GU_FP4 G15_DOWN_WIDE; do
  echo "$v=${!v-<unset>}"
done > "$STUB/theirs.env"
EOF
MD="$T/models"
for m in Muse-Glimmer-1.5-30B Muse-Glimmer-1.5-30B-NVFP4; do
  mkdir -p "$MD/$m"; echo '{}' > "$MD/$m/config.json"; echo '{}' > "$MD/$m/model.safetensors.index.json"
done
B="$T/bin"; mkdir -p "$B"
cat > "$B/docker" <<'EOF'
#!/usr/bin/env bash
echo "docker $*" >> "$STUB/docker.log"
case "$1" in
  info) exit 0 ;;
  container) [ -n "${STUB_OWN:-}" ] ;;
  ps) [ -n "${STUB_PS:-}" ] && echo "$STUB_PS"; exit 0 ;;
  *) exit 0 ;;
esac
EOF
printf '#!/bin/sh\nexit 1\n' > "$B/pgrep"
chmod +x "$B/docker" "$B/pgrep"

run() {  # run [VAR=value ...]: serve.sh with the stand-ins; output in $T/out, their env in $T/theirs.env
  rm -f "$T/theirs.env" "$T/docker.log"
  env PATH="$B:$PATH" STUB="$T" DIFFBOT_DIR="$DB" MODELS_DIR="$MD" KEY_FILE="$T/key" CACHE_DIR="$T/cache" \
    MEM_PREP=0 MIN_FREE_GIB=0 DETACH=1 "$@" "$HERE/serve.sh" > "$T/out" 2>&1
}
got() { grep "^$1=" "$T/theirs.env" 2>/dev/null | cut -d= -f2- | sed 's/^<unset>$//'; }
raw() { grep "^$1=" "$T/theirs.env" 2>/dev/null | cut -d= -f2-; }  # <unset> kept

run; rc=$?
key="$(cat "$T/key" 2>/dev/null)"
[ "$rc" = 0 ] && [ "$(got PORT)" = 8888 ] && [ "$(got BIND)" = 127.0.0.1 ] && [ "$(got SERVED)" = muse-glimmer ] &&
  [ "$(got NAME)" = gb10-vllm-muse-diffbot ] && [ "$(got REPLACE)" = 1 ] && [ "$(got MODELS_DIR)" = "$MD" ] &&
  [ "$(got CACHE_DIR)" = "$T/cache" ] && [ -d "$T/cache" ]
check "their serve.sh gets port 8888, 127.0.0.1, muse-glimmer, our container name, REPLACE=1, the folders" $?
[[ "$key" =~ ^[0-9a-f]{32}$ ]] && [ "$(got API_KEY)" = "$key" ] && [ "$(stat -c %a "$T/key")" = 600 ] &&
  grep -q "export GB10_API_KEY=\$(cat $T/key)" "$T/out"
check "a key made once, mode 600, handed to their server; the line for ../bench printed" $?
run; [ "$(cat "$T/key")" = "$key" ] && [ "$(got API_KEY)" = "$key" ]
check "the next start keeps the same key" $?
run API_KEY=mine; [ "$(got API_KEY)" = mine ] && [ "$(cat "$T/key")" = "$key" ] && grep -q "<your API_KEY>" "$T/out"
check "API_KEY from the shell wins, the kept key untouched" $?
run UTIL=0.6 NUM_SPEC=15 HOST=0.0.0.0; [ "$(got UTIL)" = 0.6 ] && [ "$(got NUM_SPEC)" = 15 ] && [ "$(got BIND)" = 0.0.0.0 ]
check "their own settings pass through; HOST is their BIND" $?

run DIFFBOT_DIR="$T/none"; rc=$?
[ "$rc" = 1 ] && grep -q "fetch.sh stack" "$T/out" && [ ! -f "$T/theirs.env" ]
check "no Diffbot stack: points to fetch.sh stack" $?
mv "$MD/Muse-Glimmer-1.5-30B" "$T/bf16.x"; run; rc=$?
[ "$rc" = 1 ] && grep -q "no meta-models/Muse-Glimmer-1.5-30B at $MD/Muse-Glimmer-1.5-30B: .*fetch.sh bf16" "$T/out"
check "no BF16 release: points to fetch.sh bf16" $?
mv "$T/bf16.x" "$MD/Muse-Glimmer-1.5-30B"
mv "$MD/Muse-Glimmer-1.5-30B-NVFP4" "$T/nv.x"; run; rc=$?
[ "$rc" = 1 ] && grep -q "fetch.sh nvfp4" "$T/out"
check "no NVFP4 release: points to fetch.sh nvfp4" $?
mv "$T/nv.x" "$MD/Muse-Glimmer-1.5-30B-NVFP4"

run STUB_PS=gb10-vllm-muse-glimmer; rc=$?
[ "$rc" = 1 ] && grep -q "container gb10-vllm-muse-glimmer runs" "$T/out" && [ ! -f "$T/theirs.env" ]
check "refuses beside another model server" $?
run STUB_OWN=1; [ -f "$T/theirs.env" ] && grep -q "docker rm -f gb10-vllm-muse-diffbot" "$T/docker.log"
check "an earlier start of this server is removed first" $?
run MIN_FREE_GIB=100000; rc=$?
[ "$rc" = 1 ] && grep -q "GiB available" "$T/out" && [ ! -f "$T/theirs.env" ]
check "refuses with too little memory available" $?

A="$T/hooks-adapter"; mkdir -p "$A"; echo '{"r": 16}' > "$A/adapter_config.json"; echo x > "$A/adapter_model.safetensors"
run LORAS="hooks=$A" EXTRA_ARGS=--foo; rc=$?
[ "$rc" = 0 ] && [ "$(got EXTRA_ARGS)" = "--foo --enable-lora --max-lora-rank 16 --max-loras 1 --lora-modules hooks=/root/.cache/loras/hooks" ] &&
  cmp -s "$A/adapter_model.safetensors" "$T/cache/loras/hooks/adapter_model.safetensors" && [ -f "$T/cache/loras/hooks/adapter_config.json" ] &&
  [ -z "$(run && got EXTRA_ARGS)" ]
check "LORAS: the adapter copied into the cache their container mounts, vLLM's LoRA flags, rank cap 16" $?
OFF="G15_SKIP51=0 G15_SKIPHEAD=0 G15_NORM_PACK=0 G15_ATT_PACK= G15_PACK46= G15_SILU_FP4=0 G15_GU_FP4=0 G15_DOWN_WIDE=0"
envset() { local p; for p in $OFF; do [ "$(raw "${p%%=*}")" = "${p#*=}" ] || return 1; done; }
unset_all() { local p; for p in $OFF; do [ "$(raw "${p%%=*}")" = "<unset>" ] || return 1; done; }
run LORAS="hooks=$A"; envset && run && unset_all
check "LORAS: their pieces that go past vLLM's LoRA wrappers off (skips, n87 and its users, SiLU/gate_up/down kernels); untouched without" $?
run LORAS="hooks=$A" G15_SILU_FP4=1 G15_ATT_PACK=once; [ "$(raw G15_SILU_FP4)" = 1 ] && [ "$(raw G15_ATT_PACK)" = once ] && [ "$(raw G15_NORM_PACK)" = 0 ]
check "LORAS: a switch set in the shell is kept" $?
B2="$T/r1"; mkdir -p "$B2"; echo '{"r": 1}' > "$B2/adapter_config.json"; echo y > "$B2/adapter_model.bin"
run LORAS="hooks=$A,abl=$B2"; [[ "$(got EXTRA_ARGS)" == *"--max-lora-rank 16 --max-loras 2 --lora-modules hooks=/root/.cache/loras/hooks abl=/root/.cache/loras/abl" ]]
check "two adapters: the larger rank, two slots" $?
run LORAS="hooks=$T/none"; rc=$?; [ "$rc" = 1 ] && grep -q "no PEFT adapter" "$T/out" && [ ! -f "$T/theirs.env" ]
check "a missing adapter refused" $?
run LORAS="muse-glimmer=$A"; rc=$?; [ "$rc" = 2 ] && [ ! -f "$T/theirs.env" ]
check "an adapter named like the base refused" $?

run DRY_RUN=1; rc=$?
[ "$rc" = 0 ] && [ "$(got DRY_RUN)" = 1 ] && [ ! -f "$T/docker.log" ]
check "DRY_RUN=1: their dry run, no docker call of ours" $?
run DETACH=0; grep -q "docker logs -f gb10-vllm-muse-diffbot" "$T/docker.log"
check "in the foreground: follows the container's log" $?

if [ "$fails" = 0 ]; then echo "test-lane: all ok"; else echo "test-lane: $fails failed"; exit 1; fi
