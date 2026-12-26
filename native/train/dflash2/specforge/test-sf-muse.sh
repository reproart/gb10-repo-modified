#!/usr/bin/env bash
# sf-muse.sh against stand-ins (no GPU, no SGLang, no SpecForge): a fake SGLang venv, a
# TRAIN_CACHE with the view, the canonical draft and the tokens, a fake checkpoint. Checks
# the train commands it would start (SF_DRY_RUN=1): the capture server on the NVFP4
# checkpoint with layers 2 14 26 38 50 (SGLang's capture ids for Meta's 1 13 25 37 49) and the
# W4A16_NVFP4 embedding patch (../../../patches/gb10_muse_embed.py),
# SpecForge's target the BF16 view, the Muse preset and config; the refusals (no SGLang
# venv, a missing view / draft / tokens, export without its two arguments).
#   ./test-sf-muse.sh
# shellcheck disable=SC2319  # check takes the status of the test before it
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
T="$(mktemp -d)"
trap 'python3 -c "import shutil, sys; shutil.rmtree(sys.argv[1], ignore_errors=True)" "$T"' EXIT
fails=0
check() { if [ "$2" = 0 ]; then echo "ok   $1"; else echo "FAIL $1"; fails=$((fails + 1)); fi; }

SV="$T/venv-sglang"; mkdir -p "$SV/bin"; ln -s "$(command -v python3)" "$SV/bin/python"
TC="$T/cache"; D="$TC/dflash2"; mkdir -p "$D/muse-target-view" "$D/muse-canonical"; echo '{}' > "$D/train-tokens-muse.jsonl"
: > "$D/muse-target-view/model.safetensors"
M="$T/muse-nvfp4"; B="$T/muse-bf16"; mkdir -p "$M" "$B"; echo '{"model_type": "muse_glimmer"}' > "$M/config.json"

run() {  # run [VAR=value ...] -- args: sf-muse.sh with the stand-ins; output in $T/out
  local envs=()
  while [ $# -gt 0 ] && [ "$1" != -- ]; do envs+=("$1"); shift; done
  [ "${1:-}" = -- ] && shift
  env SGLANG_VENV="$SV" TRAIN_CACHE="$TC" MODEL_DIR="$M" MODEL_BF16_DIR="$B" SF_DRY_RUN=1 RUN=t MIN_SEQUENCES=0 "${envs[@]}" \
    "$HERE/sf-muse.sh" "$@" > "$T/out" 2>&1
}
line() { grep "^$1 " "$T/out"; }

run -- train; rc=$?
cap="$(line capture)"; tr_="$(line train)"
[ "$rc" = 0 ] && [[ "$cap" == *"--model-path $M "* ]] && [[ "$cap" == *"--return-aux-hidden-state-layer-ids 2 14 26 38 50 "* ]] &&
  [[ "$cap" == *"--enable-return-aux-hidden-states"* ]] && [[ "$cap" == *"--speculative-algorithm DFLASH"* ]] &&
  [[ "$cap" == *"--mem-fraction-static 0.2 "* ]] && [[ "$cap" == *"--language-model-only"* ]] && [[ "$cap" == *"--skip-tokenizer-init"* ]]
check "capture: Muse NVFP4, layers 2 14 26 38 50 (layer inputs = Meta's outputs 1 13 25 37 49), mem 0.2, no vision tower" $?
[[ "$tr_" == *"specforge train -c $HERE/muse-dflash2-ru.yaml --role both"* ]] &&
  [[ "$tr_" == *"model.target_model_path=$D/muse-target-view "* ]] && [[ "$tr_" == *"draft=$HERE/muse-glimmer-dflash2.yaml "* ]] &&
  [[ "$tr_" == *"initialization.checkpoint=$D/muse-canonical "* ]] && [[ "$tr_" == *"data.prompts_path=$D/train-tokens-muse.jsonl "* ]] &&
  [[ "$tr_" == *"output_dir=$D/runs/t "* ]] && [[ "$tr_" == *"run_id=muse-dflash2-t "* ]]
check "trainer: the Muse config and preset, the BF16 view as target, the converted draft, the Muse tokens" $?
P="$(cd "$HERE/../../../patches" && pwd)"
[[ "$cap" == "capture env "*" PYTHONPATH=$P"*" GB10_MUSE_EMBED=1 "*"-m sglang.launch_server "* ]] && [ -f "$P/gb10_muse_embed.py" ] &&
  grep -q '"GB10_MUSE_EMBED") == "1"' "$P/sitecustomize.py"
check "capture: the W4A16_NVFP4 embedding patch (GB10_MUSE_EMBED=1, native/patches on PYTHONPATH)" $?
[[ "$cap" == "capture env PATH=$TC/specforge-muse-venv-"*"/bin:$SV/bin:"*" MAX_JOBS=2 "* ]]
check "capture: both venvs' bin/ on PATH (SGLang's JIT runs a bare ninja), MAX_JOBS 2" $?
run JIT_JOBS=6 CUDA_HOME=/opt/cuda-x -- train
[[ "$(line capture)" == *":/opt/cuda-x/bin:"*" CUDA_HOME=/opt/cuda-x MAX_JOBS=6 "* ]]
check "capture: CUDA_HOME's bin/ on PATH and passed on, JIT_JOBS as MAX_JOBS" $?
[[ "$tr_" == "train   env PYTHONPATH=$P"*" GB10_SF_SAVE=1 specforge train "* ]] &&
  grep -q '"GB10_SF_SAVE") == "1"' "$P/sitecustomize.py" && [ -f "$P/gb10_sf_save.py" ]
check "trainer: checkpoints without the host copy of the optimizer state (GB10_SF_SAVE=1)" $?
[[ "$(line master)" == *"mooncake_master"*"--rpc_port=35551"* ]]
check "store: mooncake_master on 35551" $?

run ATTEMPT=a1 -- train
[[ "$(line train)" == *"control_dir=$D/runs/t/attempt-a1/control "* ]] &&
  [[ "$(line train)" == *"consumer_state_dir=$D/runs/t/attempt-a1/consumer-state"* ]] &&
  [[ "$(line train)" == *"output_dir=$D/runs/t "* ]] && [[ "$(line train)" == *"data.cache_dir=$D/runs/t/cache "* ]]
check "trainer: control and consumer state per attempt (SpecForge refuses a reused one), checkpoints per run" $?
run -- train; [[ "$(line train)" =~ control_dir=$D/runs/t/attempt-[0-9]{8}-[0-9]{6}/control ]]
check "trainer: a fresh attempt directory by default" $?

run CAPTURE_MEM=0.3 -- train data.max_prompts=32; [[ "$(line capture)" == *"--mem-fraction-static 0.3 "* ]] && [[ "$(line train)" == *" data.max_prompts=32" ]]
check "CAPTURE_MEM and trailing overrides pass through" $?

grep -q "2 14 26 38 50" "$HERE/sf-muse.sh" && python3 - "$HERE/muse-glimmer-dflash2.yaml" <<'EOF'
import re, sys
text = open(sys.argv[1]).read()
block = text[text.index("target_layer_ids:"):]
ids = [int(x) for x in re.findall(r"^\s*-\s*(\d+)", block, re.M)[:5]]
sys.exit(0 if ids == [2, 14, 26, 38, 50] else 1)
EOF
check "the preset's target_layer_ids are the capture ids the server is started with" $?

run SGLANG_VENV="$T/none" -- train; rc=$?
[ "$rc" != 0 ] && grep -q "no SGLang venv" "$T/out"
check "refuses without the SGLang 1.0.1 venv" $?

python3 -c "import os, sys; os.rename(sys.argv[1], sys.argv[1] + '.x')" "$D/muse-canonical"
run -- train; rc=$?
[ "$rc" != 0 ] && grep -q "sf-muse.sh convert" "$T/out"
check "refuses train without the converted draft (says to convert)" $?
python3 -c "import os, sys; os.rename(sys.argv[1] + '.x', sys.argv[1])" "$D/muse-canonical"

python3 -c "import os, sys; os.remove(sys.argv[1])" "$D/train-tokens-muse.jsonl"
run -- train; rc=$?
[ "$rc" != 0 ] && grep -q "sf-muse.sh prepare" "$T/out"
check "refuses train without the tokens (says to prepare)" $?

echo "{}" > "$D/train-tokens-muse.jsonl"
mv "$D/muse-target-view/model.safetensors" "$T/w"; ln -s "$T/w" "$D/muse-target-view/model.safetensors"
run -- train; rc=$?
[ "$rc" != 0 ] && grep -q "old view: ./sf-muse.sh view" "$T/out"
check "refuses train on an old view (symlinked weights, which SpecForge refuses)" $?
rm "$D/muse-target-view/model.safetensors"; mv "$T/w" "$D/muse-target-view/model.safetensors"

touch -d '+1 minute' "$D/regen-muse.jsonl"
run -- train; rc=$?
[ "$rc" != 0 ] && grep -q "is newer than .*: ./sf-muse.sh prepare" "$T/out"
check "refuses train on tokens older than regen-muse.jsonl (says to prepare)" $?
rm "$D/regen-muse.jsonl"

run MIN_SEQUENCES=5 -- train; rc=$?
[ "$rc" != 0 ] && grep -q "only 1 sequences" "$T/out"
check "refuses a full run on too few sequences (a trial's)" $?
run MIN_SEQUENCES=5 -- train data.max_prompts=32; rc=$?
[ "$rc" = 0 ]
check "a smoke run (data.max_prompts) passes the size check" $?

run -- export onlyone; rc=$?
[ "$rc" = 2 ] && grep -q "usage" "$T/out"
check "export wants CKPT and OUT" $?

run -- bogus; rc=$?
[ "$rc" = 2 ]
check "refuses an unknown command" $?

if [ "$fails" = 0 ]; then echo "test-sf-muse: all ok"; else echo "test-sf-muse: $fails failed"; exit 1; fi
