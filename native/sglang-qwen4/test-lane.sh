#!/usr/bin/env bash
# serve.sh against stubs (no GPU, no docker, no network): `docker` records the
# command it would run; stand-in checkpoint, draft and adapter directories.
# Checks the SGLang command for: the default (NVFP4 + FP8 hooks, MTP, sojufx's flags, the
# arch environment, the <image> fix), FP8_* auto per weights / strategy / adapter, NVFP4 + DFlash2 (PLE in GPU memory, the draft
# read-only, block verification, mem 0.65), each of sojufx's flags off, no
# ReplaySSM without a draft, no <image> fix without images, the CUDA-graph cap,
# an adapter (the LoRA patch next to the <image> fix), PROFILE=1 (admin key, trace
# directory); and the refusals (no
# draft for DFlash2, a bad strategy).
#   ./test-lane.sh
# shellcheck disable=SC2319  # check takes the status of the test before it
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT
fails=0
check() { if [ "$2" = 0 ]; then echo "ok   $1"; else echo "FAIL $1"; fails=$((fails + 1)); fi; }

M="$T/fp8"; N="$T/nvfp4"; D="$T/draft"; L="$T/lora"
mkdir -p "$M" "$N" "$D" "$L"
echo '{}' > "$M/config.json"; echo '{}' > "$N/config.json"; echo '{}' > "$D/config.json"
printf '{"peft_type": "LORA", "r": 8, "target_modules": ["q_proj", "o_proj"]}' > "$L/adapter_config.json"
B="$T/bin"; mkdir -p "$B"
cat > "$B/docker" <<'EOF'
#!/usr/bin/env bash
case "$1" in
  info|image|ps) exit 0 ;;
  run) shift; printf '%s\n' "$@" > "$STUB/cmd"; exit 0 ;;
esac
exit 0
EOF
chmod +x "$B/docker"
PORT_FREE=$((20000 + RANDOM % 20000))

run() {  # run [VAR=value ...]: serve.sh with the stand-ins; the command in $T/cmd, output in $T/out
  rm -f "$T/cmd"
  env PATH="$B:$PATH" STUB="$T" IMAGE_DIGEST=sha256:abc MEM_PREP=0 MIN_FREE_GIB=0 PORT="$PORT_FREE" \
    MODEL_DIR="$M" DRAFT_DIR="$D" CACHE_DIR="$T/cache" "$@" "$HERE/serve.sh" > "$T/out" 2>&1
}
has() { grep -qxF -- "$1" "$T/cmd" 2>/dev/null; }
after() { grep -A1 -xF -- "$1" "$T/cmd" 2>/dev/null | sed -n 2p; }
patches() { grep -x 'GB10_PATCHES=.*' "$T/cmd" 2>/dev/null | head -1; }

run; rc=$?
[ "$rc" = 0 ] && [ "$(after --model-path)" = "$M" ] && [ "$(after --speculative-algorithm)" = NEXTN ] &&
  [ "$(after --mem-fraction-static)" = 0.65 ] && [ "$(after --kv-cache-dtype)" = fp8_e4m3 ] && has --no-ple-offload-embedding &&
  [ "$(after --context-length)" = 262144 ]
check "default: NVFP4 (PLE in GPU memory), MTP, mem 0.65, FP8 KV, 262K context" $?
run KV_DTYPE=bf16 CONTEXT_LENGTH=; [ "$(after --kv-cache-dtype)" = bf16 ] && ! has --context-length
check "KV_DTYPE=bf16 CONTEXT_LENGTH=: BF16 KV, the model's own context" $?
run WEIGHTS=fp8; rc=$?
[ "$rc" = 0 ] && [ "$(after --mem-fraction-static)" = 0.60 ] && ! has --no-ple-offload-embedding
check "WEIGHTS=fp8: PLE in unified memory, mem 0.60" $?
has --enable-linear-replayssm-spec && [ "$(after --mamba-track-interval)" = 1024 ] &&
  [ "$(after --hybrid-cache-checkpoints-level)" = 3 ] && has --enable-cache-report && has --sleep-on-idle &&
  has --enable-strict-thinking && ! has --cuda-graph-max-bs-decode
check "default: sojufx's flags (ReplaySSM, GDN checkpoints 1024 / level 3, cache report, sleep, strict thinking)" $?
has TORCH_CUDA_ARCH_LIST=12.1a && has FLASHINFER_CUDA_ARCH_LIST=12.1a && has CUTE_DSL_ARCH=sm_121a &&
  [ "$(patches)" = "GB10_PATCHES=sglang_qwen_image_alias.py" ] && has "$HERE/patches:/gb10-patches:ro"
check "default: the 12.1a arch environment, the <image> fix mounted and named (no GEMV dispatch)" $?
run WEIGHTS=nvidia MODEL_DIR="$N"; rc=$?
[ "$rc" = 0 ] && [ "$(after --model-path)" = "$N" ] && has --no-ple-offload-embedding &&
  [ "$(after --mem-fraction-static)" = 0.65 ] && has GB10_FP8_SIDE=1 && has GB10_FP8_TARGET_HEAD=1
check "WEIGHTS=nvidia: as nvfp4 (PLE in GPU memory, mem 0.65, the FP8 hooks)" $?
run WEIGHTS=nvidia MODEL_DIR="$N" ABLATE="$T/fp8/config.json"; rc=$?
[ "$rc" != 0 ] && [ ! -f "$T/cmd" ] && grep -q "ABLATE: not with WEIGHTS=nvidia" "$T/out"
check "WEIGHTS=nvidia: refuses ABLATE (4-bit experts)" $?
run WEIGHTS=radix; rc=$?
[ "$rc" != 0 ] && [ ! -f "$T/cmd" ] && grep -q "WEIGHTS must be" "$T/out"
check "refuses unknown weights" $?
run; [ "$(after --moe-runner-backend)" = flashinfer_cutlass ]
check "default (NVFP4): --moe-runner-backend flashinfer_cutlass" $?
run WEIGHTS=fp8 MODEL_DIR="$M"; ! has --moe-runner-backend
check "WEIGHTS=fp8: SGLang's MoE backend" $?
run MOE_BACKEND=; ! has --moe-runner-backend
check "MOE_BACKEND= : SGLang's MoE backend" $?
run MOE_BACKEND=triton; [ "$(after --moe-runner-backend)" = triton ]
check "MOE_BACKEND=triton" $?
run LORA="mine=$L"; ! has --moe-runner-backend
check "an adapter: SGLang's MoE backend" $?
run GEMV_FIX=1; [ "$(patches)" = "GB10_PATCHES=sglang_qwen_image_alias.py sglang_sm12x_gemv_dispatch.py" ]
check "GEMV_FIX=1: the SM12x GEMV dispatch patch named" $?

run WEIGHTS=nvfp4 MODEL_DIR="$N" STRATEGY=dflash2; rc=$?
[ "$rc" = 0 ] && has --no-ple-offload-embedding && [ "$(after --speculative-algorithm)" = DFLASH ] &&
  [ "$(after --speculative-draft-model-path)" = "$D" ] && has "$D:$D:ro" && has --speculative-use-block-verification &&
  [ "$(after --mem-fraction-static)" = 0.65 ] && has --enable-linear-replayssm-spec
check "nvfp4 + dflash2: PLE in GPU memory, the draft read-only, block verification, mem 0.65, ReplaySSM" $?

run REPLAYSSM=0 MAMBA_TRACK= CACHE_LEVEL= CACHE_REPORT=0 SLEEP_ON_IDLE=0 STRICT_THINKING=0 ARCH_ENV=0 IMAGE_FIX=0 GEMV_FIX=0; rc=$?
[ "$rc" = 0 ] && ! has --enable-linear-replayssm-spec && ! has --mamba-track-interval && ! has --hybrid-cache-checkpoints-level &&
  ! has --enable-cache-report && ! has --sleep-on-idle && ! has --enable-strict-thinking &&
  ! has TORCH_CUDA_ARCH_LIST=12.1a && [ -z "$(patches)" ] && ! has "$HERE/patches:/gb10-patches:ro"
check "each of sojufx's flags off: none of them, no patches mounted" $?

run STRATEGY=off; rc=$?
[ "$rc" = 0 ] && ! has --enable-linear-replayssm-spec && ! has --speculative-algorithm
check "STRATEGY=off: no draft, no ReplaySSM (it verifies drafts)" $?

run MULTIMODAL=0; rc=$?
[ "$rc" = 0 ] && ! has --enable-multimodal && [ -z "$(patches)" ]
check "MULTIMODAL=0: no <image> fix" $?

run CUDA_GRAPH_BS=4 MAX_RUNNING=4; rc=$?
[ "$rc" = 0 ] && [ "$(after --cuda-graph-max-bs-decode)" = 4 ] && [ "$(after --max-running-requests)" = 4 ]
check "CUDA_GRAPH_BS=4 MAX_RUNNING=4: both flags" $?

run LORA="mine=$L"; rc=$?
[ "$rc" = 0 ] && has --enable-lora && has "mine=$L" && [ "$(patches)" = "GB10_PATCHES=sglang_qwen4_lora.py sglang_qwen_image_alias.py" ]
check "an adapter: the LoRA patch next to the <image> fix" $?

run PROFILE=1 PROFILE_DIR="$T/prof"; rc=$?
key="$(cat "$T/cache/admin-api-key" 2>/dev/null)"
[ "$rc" = 0 ] && [ -n "$key" ] && [ "$(after --admin-api-key)" = "$key" ] && has "$T/prof:$T/prof" &&
  [ "$(stat -c %a "$T/cache/admin-api-key")" = 600 ]
check "PROFILE=1: an admin key (saved, mode 600) and the trace directory mounted" $?
run; ! has --admin-api-key
check "no admin key without PROFILE" $?

run; rc=$?
[ "$rc" = 0 ] && has "$HERE/../patches:/gb10-native-patches:ro" && has GB10_FP8_SIDE=1 &&
  has GB10_FP8_TARGET_HEAD=1 && ! has GB10_FP8_DFLASH=1
check "default (NVFP4, MTP): FP8 side layers and heads" $?
run STRATEGY=dflash2; rc=$?
[ "$rc" = 0 ] && has GB10_FP8_SIDE=1 && has GB10_FP8_DFLASH=1 && ! has GB10_FP8_TARGET_HEAD=1
check "default with DFlash2: FP8 side layers and the draft, BF16 heads" $?
run WEIGHTS=fp8; ! has "$HERE/../patches:/gb10-native-patches:ro" && ! has GB10_FP8_SIDE=1
check "WEIGHTS=fp8: no FP8 hooks, native patches not mounted" $?
run LORA="mine=$L"; ! has GB10_FP8_SIDE=1 && ! has GB10_FP8_TARGET_HEAD=1
check "an adapter: no FP8 hooks by default" $?
run FP8_SIDE=0 FP8_HEAD=0; ! has "$HERE/../patches:/gb10-native-patches:ro"
check "FP8_SIDE=0 FP8_HEAD=0: off" $?
run WEIGHTS=fp8 FP8_SIDE=1 FP8_HEAD=1; rc=$?
[ "$rc" = 0 ] && has "$HERE/../patches:/gb10-native-patches:ro" && has GB10_FP8_SIDE=1 && has GB10_FP8_SIDE_PREFILL=w8a8 &&
  has GB10_FP8_TARGET_HEAD=1 && has GB10_FP8_DRAFT_HEAD=1 && ! has GB10_FP8_DFLASH=1 && grep -q "gb10-native-patches:\$PYTHONPATH" "$T/cmd"
check "FP8_SIDE=1 FP8_HEAD=1 (MTP): the hooks' environment, ../patches mounted and first on PYTHONPATH" $?
run STRATEGY=dflash2 FP8_SIDE=1 FP8_DFLASH=1 FP8_SIDE_PREFILL=w8a8; rc=$?
[ "$rc" = 0 ] && has GB10_FP8_DFLASH=1 && has GB10_FP8_SIDE_PREFILL=w8a8 && has GB10_FP8_SIDE_PREFILL_ROWS=2048 && ! has GB10_FP8_TARGET_HEAD=1
check "DFlash2 with FP8_SIDE, FP8_DFLASH and the W8A8 prefill" $?
run STRATEGY=dflash2 FP8_HEAD=1; rc=$?
[ "$rc" != 0 ] && [ ! -f "$T/cmd" ] && grep -q "FP8_HEAD=1 is for STRATEGY=mtp" "$T/out"
check "refuses FP8_HEAD with DFlash2 (its worker reads the BF16 head)" $?
run FP8_DFLASH=1; rc=$?
[ "$rc" != 0 ] && [ ! -f "$T/cmd" ]
check "refuses FP8_DFLASH without DFlash2" $?

run STRATEGY=dflash2 DRAFT_DIR="$T/none"; rc=$?
[ "$rc" != 0 ] && [ ! -f "$T/cmd" ] && grep -q "no DFlash2 draft" "$T/out"
check "refuses DFlash2 without the draft" $?

run STRATEGY=eagle; rc=$?
[ "$rc" != 0 ] && [ ! -f "$T/cmd" ]
check "refuses an unknown strategy" $?

if [ "$fails" = 0 ]; then echo "test-lane: all ok"; else echo "test-lane: $fails failed"; exit 1; fi
