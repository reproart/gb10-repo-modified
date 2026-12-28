#!/usr/bin/env bash
# serve.sh against stand-ins (no GPU, no Docker, no Diffbot code): a fake Diffbot
# folder whose recipe/dgx-spark/serve.sh records the environment it gets and, as
# theirs does under DRY_RUN=1, prints a docker command with the key masked; fake
# model folders, stubs for docker and pgrep. Checks what serve.sh hands their
# script (port 8888, muse-glimmer, our container name, config.sh's settings), the
# command it runs (no --api-key without API_KEY, the key with one), the refusals
# (a missing stack / checkpoint / drafter with the fetch.sh line, an unknown
# command, another model server, too little memory) and the foreground / DRY_RUN paths.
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
for v in MODELS_DIR API_KEY PORT BIND SERVED NAME CACHE_DIR REPLACE UTIL MAX_LEN MAX_SEQS DRAFTER NUM_SPEC DRY_RUN EXTRA_ARGS G15_SKIP51 G15_SKIPHEAD G15_NORM_PACK G15_ATT_PACK G15_PACK46 G15_SILU_FP4 G15_GU_FP4 G15_DOWN_WIDE; do
  echo "$v=${!v-<unset>}"
done > "$STUB/theirs.env"
[ -z "${STUB_FAIL:-}" ] || { echo "serve.sh: missing something" >&2; exit 2; }
key=(--api-key '***'); [ -z "${STUB_ODD:-}" ] || key=()
# shellcheck disable=SC2086
printf '%q ' docker run -d --pull never --name "$NAME" -p "$BIND:$PORT:8000" -v "$CACHE_DIR:/root/.cache" \
  --entrypoint bash 'vllm/vllm-openai@sha256:0f' /opt/n13/start.sh serve /model --served-model-name "$SERVED" \
  "${key[@]}" --max-model-len "$MAX_LEN" --gpu-memory-utilization "$UTIL" $EXTRA_ARGS
echo
EOF
MD="$T/models"
for m in Muse-Glimmer-1.5-30B Muse-Glimmer-1.5-30B-NVFP4 Muse-Glimmer-1.5-30B-NVFP4-assistant; do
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
  env PATH="$B:$PATH" STUB="$T" DIFFBOT_DIR="$DB" MODELS_DIR="$MD" CACHE_DIR="$T/cache" \
    MEM_PREP=0 MIN_FREE_GIB=0 DETACH=1 "$@" "$HERE/serve.sh" > "$T/out" 2>&1
}
got() { grep "^$1=" "$T/theirs.env" 2>/dev/null | cut -d= -f2- | sed 's/^<unset>$//'; }
raw() { grep "^$1=" "$T/theirs.env" 2>/dev/null | cut -d= -f2-; }  # <unset> kept
ran() { grep "^docker run " "$T/docker.log" 2>/dev/null; }          # the command serve.sh started

run; rc=$?
[ "$rc" = 0 ] && [ "$(got PORT)" = 8888 ] && [ "$(got BIND)" = 0.0.0.0 ] && [ "$(got SERVED)" = muse-glimmer ] &&
  [ "$(got NAME)" = gb10-vllm-muse-diffbot ] && [ "$(got MODELS_DIR)" = "$MD" ] && [ "$(got CACHE_DIR)" = "$T/cache" ] &&
  [ "$(got UTIL)" = 0.70 ] && [ "$(got MAX_LEN)" = 1048576 ] && [ "$(got MAX_SEQS)" = 16 ] &&
  [ "$(got DRAFTER)" = "$DB/drafter" ] && [ "$(got NUM_SPEC)" = 23 ] && [ "$(got DRY_RUN)" = 1 ] && [ -d "$T/cache" ]
check "their serve.sh (dry run) gets 8888, 0.0.0.0, muse-glimmer, our container, config.sh's UTIL / MAX_LEN / MAX_SEQS, their drafter" $?
ran | grep -q -- "--name gb10-vllm-muse-diffbot .*--entrypoint bash vllm/vllm-openai@sha256:0f .*--served-model-name muse-glimmer --max-model-len 1048576" &&
  ! ran | grep -q -- --api-key && grep -q "docker image inspect vllm/vllm-openai@sha256:0f" "$T/docker.log" && grep -q "no key" "$T/out"
check "no API_KEY: their command started without --api-key, the image checked first" $?
run API_KEY=s3cret; ran | grep -q -- "--served-model-name muse-glimmer --api-key s3cret --max-model-len" && ! grep -q s3cret "$T/out"
check "API_KEY: the key in the command, not printed" $?
run DRAFTER=meta; [ "$(got DRAFTER)" = "$MD/Muse-Glimmer-1.5-30B-NVFP4-assistant" ] && [ "$(got NUM_SPEC)" = 15 ]
check "DRAFTER=meta: Meta's folder under MODELS_DIR, 15 drafts" $?
run DRAFTER=meta META_DRAFT_DIR="$T/none"; rc=$?
[ "$rc" = 1 ] && grep -q "no drafter at $T/none (DRAFTER=meta): .*fetch.sh draft" "$T/out" && [ ! -f "$T/theirs.env" ]
check "no Meta drafter: points to fetch.sh draft" $?
run UTIL=0.6 NUM_SPEC=15 HOST=127.0.0.1 MAX_LEN=262144; [ "$(got UTIL)" = 0.6 ] && [ "$(got NUM_SPEC)" = 15 ] &&
  [ "$(got BIND)" = 127.0.0.1 ] && [ "$(got MAX_LEN)" = 262144 ]
check "settings from the shell win; HOST is their BIND" $?
run STUB_ODD=1; rc=$?; [ "$rc" = 1 ] && grep -q "does not know" "$T/out" && ! ran
check "a command without their --api-key: refused, nothing started" $?
run STUB_FAIL=1; rc=$?; [ "$rc" = 2 ] && grep -q "serve.sh: missing" "$T/out" && ! ran
check "their script's refusal passed on, nothing started" $?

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

ND='--default-chat-template-kwargs {"current_date":""}'
run DRY_RUN=1; [ "$(got EXTRA_ARGS)" = "$ND" ] && grep -qF -- "--default-chat-template-kwargs \{\\\"current_date\\\":\\\"\\\"\}" "$T/out" &&
  run TEMPLATE_DATE=1 && [ -z "$(got EXTRA_ARGS)" ]
check "TEMPLATE_DATE: no server date in the prompt by default (one argument through their script), 1 keeps it" $?
A="$T/hooks-adapter"; mkdir -p "$A"; echo '{"r": 16}' > "$A/adapter_config.json"; echo x > "$A/adapter_model.safetensors"
run LORAS="hooks=$A" EXTRA_ARGS=--foo; rc=$?
[ "$rc" = 0 ] && [ "$(got EXTRA_ARGS)" = "--foo $ND --enable-lora --max-lora-rank 16 --max-loras 1 --lora-modules hooks=/root/.cache/loras/hooks" ] &&
  cmp -s "$A/adapter_model.safetensors" "$T/cache/loras/hooks/adapter_model.safetensors" && [ -f "$T/cache/loras/hooks/adapter_config.json" ] &&
  [ "$(run && got EXTRA_ARGS)" = "$ND" ]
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
run LORAS=uncensored,hooks UNCENSORED_DIR="$B2" HOOKS_DIR="$A"
[[ "$(got EXTRA_ARGS)" == *"--max-loras 2 --lora-modules muse-glimmer-uncensored=/root/.cache/loras/muse-glimmer-uncensored hooks=/root/.cache/loras/hooks" ]] &&
  cmp -s "$B2/adapter_model.bin" "$T/cache/loras/muse-glimmer-uncensored/adapter_model.bin"
check "the short names uncensored and hooks: config.sh's folders, model ids muse-glimmer-uncensored and hooks" $?
run LORAS=uncensored UNCENSORED_DIR="$T/none"; rc=$?
[ "$rc" = 1 ] && grep -q "fetch.sh lora" "$T/out" && [ ! -f "$T/theirs.env" ]
check "uncensored not fetched: refused with the fetch.sh line" $?
run LORAS=other; rc=$?; [ "$rc" = 2 ] && grep -q "uncensored, hooks or name=directory" "$T/out" && [ ! -f "$T/theirs.env" ]
check "an unknown short name refused" $?

run DRY_RUN=1 API_KEY=s3cret; rc=$?
[ "$rc" = 0 ] && [ "$(got DRY_RUN)" = 1 ] && [ ! -f "$T/docker.log" ] && grep -q "^docker run " "$T/out" && grep -qF -- '--api-key \*\*\*' "$T/out" &&
  ! grep -q s3cret "$T/out"
check "DRY_RUN=1: the command printed, the key masked, no docker call" $?
run DETACH=0; grep -q "docker logs -f gb10-vllm-muse-diffbot" "$T/docker.log"
check "in the foreground: follows the container's log" $?

if [ "$fails" = 0 ]; then echo "test-lane: all ok"; else echo "test-lane: $fails failed"; exit 1; fi
