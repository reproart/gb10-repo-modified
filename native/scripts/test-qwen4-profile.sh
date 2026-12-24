#!/usr/bin/env bash
# models/qwen4-35b.sh through scripts/serve-sglang.sh against stubs (no GPU, no
# SGLang): a stand-in venv whose python records the sglang.launch_server command
# and the server's environment. Checks the default (NVFP4 + FP8 hooks + MTP, sojufx's
# flags, the arch environment, the <image> fix hook), MTP with the draft
# vocabulary, FP8, every flag off, an adapter (the LoRA hook), the refusals, and
# what the installer reads from the profile (SGLang 1.0.1, the cu134 index, no
# CUDA 13.0 hold) against the default profile (the hold kept).
#   scripts/test-qwen4-profile.sh
# shellcheck disable=SC2319  # check takes the status of the test before it
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT
fails=0
check() {
  if [ "$2" = 0 ]; then echo "ok   $1"; return; fi
  echo "FAIL $1"; fails=$((fails + 1))
  [ -s "$T/out" ] && sed 's/^/       | /' "$T/out" | tail -n 8   # what serve-sglang.sh said
}

N="$T/nvfp4"; F="$T/fp8"; D="$T/draft"; L="$T/lora"; W="$T/work"
mkdir -p "$N" "$F" "$D" "$L" "$W/venv-sglang-1.0.1/bin" "$W/cache" "$T/bin" "$T/include"
for d in "$N" "$F" "$D"; do echo '{}' > "$d/config.json"; done
printf '{"peft_type": "LORA", "r": 8, "target_modules": ["q_proj", "o_proj"]}' > "$L/adapter_config.json"
# The stand-in python records the server command. It answers serve-sglang.sh's build-dependency
# check (Python.h, which DGX OS lacks without python3.12-dev) with a stand-in include directory,
# so the test does not depend on the host's headers; anything else goes to python3.
: > "$T/include/Python.h"
cat > "$W/venv-sglang-1.0.1/bin/python" <<'STUB_PY'
#!/usr/bin/env bash
if [ "${1:-}" = -m ] && [ "${2:-}" = sglang.launch_server ]; then
  shift 2; printf '%s\n' "$@" > "$STUB/cmd"; env > "$STUB/env"; exit 0
fi
if [ "${1:-}" = -c ]; then
  case "${2:-}" in
    *'get_paths()["include"]'*) echo "$STUB/include"; exit 0 ;;
    *version_info*) echo 3.12; exit 0 ;;
  esac
fi
exec python3 "$@"
STUB_PY
chmod +x "$W/venv-sglang-1.0.1/bin/python"
printf '#!/bin/sh\nexit 0\n' > "$T/bin/docker"; chmod +x "$T/bin/docker"
printf '#!/bin/sh\nexit 0\n' > "$T/bin/cc"; chmod +x "$T/bin/cc"   # a C compiler, for the same check
# MTP's draft vocabulary, as model_env names its .pt (converted already: no torch here)
V="$ROOT/sglang-qwen4/draft-vocab-32768.json"
VPT="$W/cache/qwen4-draft-vocab-$(md5sum < "$V" | cut -c1-12).pt"
: > "$VPT"
PORT_FREE=$((20000 + RANDOM % 20000))

run() {  # run [VAR=value ...]
  rm -f "$T/cmd" "$T/env"
  env -u PYTHONPATH PATH="$T/bin:$PATH" STUB="$T" PROFILE=qwen4-35b GB10_WORKDIR="$W" MEM_PREP=0 MIN_FREE_GIB=0 \
    NOSWAP=0 CPUSET= PORT="$PORT_FREE" MODEL_DIR="$N" DFLASH_DIR="$D" "$@" "$ROOT/scripts/serve-sglang.sh" > "$T/out" 2>&1
}
has() { grep -qxF -- "$1" "$T/cmd" 2>/dev/null; }
after() { grep -A1 -xF -- "$1" "$T/cmd" 2>/dev/null | sed -n 2p; }
env_has() { grep -qxF -- "$1" "$T/env" 2>/dev/null; }

run; rc=$?
[ "$rc" = 0 ] && [ "$(after --model-path)" = "$N" ] && has --no-ple-offload-embedding &&
  [ "$(after --speculative-algorithm)" = NEXTN ] && [ "$(after --speculative-num-steps)" = 3 ] &&
  [ "$(after --speculative-num-draft-tokens)" = 4 ] && [ "$(after --speculative-token-map)" = "$VPT" ] &&
  ! has --speculative-draft-model-path && has --enable-linear-replayssm-spec &&
  [ "$(after --mem-fraction-static)" = 0.65 ] && [ "$(after --kv-cache-dtype)" = fp8_e4m3 ] &&
  [ "$(after --context-length)" = 262144 ] && [ "$(after --served-model-name)" = qwen4-35b ]
check "default: NVFP4 (PLE in GPU memory), MTP 3/1/4 with Qwen4's 32K draft vocabulary, mem 0.65, FP8 KV, 262K" $?
run KV_DTYPE=bf16 CONTEXT_LENGTH=; [ "$(after --kv-cache-dtype)" = bf16 ] && ! has --context-length
check "KV_DTYPE=bf16 CONTEXT_LENGTH=: BF16 KV, the model's own context" $?
run STRATEGY=dflash2; rc=$?
[ "$rc" = 0 ] && [ "$(after --speculative-algorithm)" = DFLASH ] && [ "$(after --speculative-draft-model-path)" = "$D" ] &&
  [ "$(after --speculative-dflash-block-size)" = 8 ] && has --speculative-use-block-verification &&
  [ "$(after --mem-fraction-static)" = 0.65 ] && [ "$(after --kv-cache-dtype)" = fp8_e4m3 ] &&
  [ "$(after --served-model-name)" = qwen4-35b ]
check "STRATEGY=dflash2: block 8 with block verification, mem 0.65" $?
run; rc=$?
has --enable-linear-replayssm-spec && [ "$(after --mamba-track-interval)" = 1024 ] &&
  [ "$(after --hybrid-cache-checkpoints-level)" = 3 ] && has --sleep-on-idle && has --enable-strict-thinking &&
  has --enable-cache-report && [ "$(after --qsa-indexer-dtype)" = fp8_e4m3 ] && [ "$(after --mamba-ssm-dtype)" = bfloat16 ] &&
  [ "$(after --linear-attn-decode-backend)" = flashinfer ] && has --enable-multimodal && [ "$(after --tool-call-parser)" = qwen4 ]
check "default: sojufx's flags, the cookbook's QSA / GDN settings, images, qwen4 parsers" $?
env_has TORCH_CUDA_ARCH_LIST=12.1a && env_has CUTE_DSL_ARCH=sm_121a && env_has GB10_QWEN_IMAGE_ALIAS=1 && ! env_has GB10_QWEN4_GEMV=1 &&
  ! env_has GB10_QWEN4_LORA=1 && grep -q "^PYTHONPATH=$ROOT/patches" "$T/env"
check "default: the 12.1a arch environment, the <image> hook on (GEMV hook off), patches/ on PYTHONPATH" $?
run; [ "$(after --moe-runner-backend)" = flashinfer_cutlass ]
check "default (NVFP4): --moe-runner-backend flashinfer_cutlass" $?
run WEIGHTS=fp8 MODEL_DIR="$F"; ! has --moe-runner-backend
check "WEIGHTS=fp8: SGLang's MoE backend" $?
run MOE_BACKEND=; ! has --moe-runner-backend
check "MOE_BACKEND= : SGLang's MoE backend" $?
run MOE_BACKEND=triton; [ "$(after --moe-runner-backend)" = triton ]
check "MOE_BACKEND=triton" $?
run LORA="mine=$L"; ! has --moe-runner-backend
check "an adapter: SGLang's MoE backend" $?
run GEMV_FIX=1; env_has GB10_QWEN4_GEMV=1
check "GEMV_FIX=1: the SM12x GEMV hook on" $?

run DRAFT_VOCAB=0; rc=$?
[ "$rc" = 0 ] && ! has --speculative-token-map
check "DRAFT_VOCAB=0: no token map" $?

run WEIGHTS=fp8 MODEL_DIR="$F" STRATEGY=mtp; rc=$?
[ "$rc" = 0 ] && [ "$(after --model-path)" = "$F" ] && ! has --no-ple-offload-embedding && [ "$(after --mem-fraction-static)" = 0.60 ]
check "WEIGHTS=fp8 with MTP: PLE in unified memory, mem 0.60" $?
run WEIGHTS=nvidia MODEL_DIR="$N"; rc=$?
[ "$rc" = 0 ] && has --no-ple-offload-embedding && [ "$(after --mem-fraction-static)" = 0.65 ] &&
  env_has GB10_FP8_SIDE=1 && env_has GB10_FP8_TARGET_HEAD=1
check "WEIGHTS=nvidia: as nvfp4 (PLE in GPU memory, mem 0.65, the FP8 hooks)" $?

run STRATEGY=off REPLAYSSM=0 MAMBA_TRACK= CACHE_LEVEL= SLEEP_ON_IDLE=0 STRICT_THINKING=0 ARCH_ENV=0 IMAGE_FIX=0 GEMV_FIX=0; rc=$?
[ "$rc" = 0 ] && ! has --speculative-algorithm && ! has --enable-linear-replayssm-spec && ! has --mamba-track-interval &&
  ! has --hybrid-cache-checkpoints-level && ! has --sleep-on-idle && ! has --enable-strict-thinking &&
  ! env_has TORCH_CUDA_ARCH_LIST=12.1a && ! env_has GB10_QWEN_IMAGE_ALIAS=1 && ! env_has GB10_QWEN4_GEMV=1
check "everything off: no draft, none of sojufx's flags, no arch environment, no hook" $?

run LORA="mine=$L"; rc=$?
[ "$rc" = 0 ] && has --enable-lora && has "mine=$L" && has --lora-strict-loading && env_has GB10_QWEN4_LORA=1
check "an adapter: --enable-lora, strict loading, the LoRA hook" $?

run; env_has GB10_FP8_SIDE=1 && env_has GB10_FP8_TARGET_HEAD=1 && ! env_has GB10_FP8_DFLASH=1
check "default (NVFP4, MTP): FP8 side layers and heads" $?
run STRATEGY=dflash2; env_has GB10_FP8_SIDE=1 && env_has GB10_FP8_DFLASH=1 && ! env_has GB10_FP8_TARGET_HEAD=1
check "default with DFlash2: FP8 side layers and the draft, BF16 heads" $?
run WEIGHTS=fp8 MODEL_DIR="$F"; ! env_has GB10_FP8_SIDE=1 && ! env_has GB10_FP8_TARGET_HEAD=1
check "WEIGHTS=fp8: no FP8 hooks" $?
run LORA="mine=$L"; ! env_has GB10_FP8_SIDE=1 && ! env_has GB10_FP8_TARGET_HEAD=1
check "an adapter: no FP8 hooks by default" $?
run WEIGHTS=fp8 MODEL_DIR="$F" FP8_SIDE=1 FP8_HEAD=1; rc=$?
[ "$rc" = 0 ] && env_has GB10_FP8_SIDE=1 && env_has GB10_FP8_SIDE_PREFILL=w8a8 && env_has GB10_FP8_TARGET_HEAD=1 &&
  env_has GB10_FP8_DRAFT_HEAD=1 && ! env_has GB10_FP8_DFLASH=1 && grep -q "^PYTHONPATH=$ROOT/patches" "$T/env"
check "MTP with FP8_SIDE and FP8_HEAD: the hooks' environment" $?
run STRATEGY=dflash2 FP8_SIDE=1 FP8_DFLASH=1 FP8_SIDE_PREFILL=w8a8; rc=$?
[ "$rc" = 0 ] && env_has GB10_FP8_DFLASH=1 && env_has GB10_FP8_SIDE_PREFILL_ROWS=2048 && ! env_has GB10_FP8_TARGET_HEAD=1
check "DFlash2 with FP8_SIDE, FP8_DFLASH, the W8A8 prefill" $?
run STRATEGY=dflash2 FP8_HEAD=1; rc=$?
[ "$rc" != 0 ] && [ ! -f "$T/cmd" ] && grep -q "FP8_HEAD=1 is for STRATEGY=mtp" "$T/out"
check "refuses FP8_HEAD with DFlash2" $?

run STRATEGY=eagle; rc=$?
[ "$rc" != 0 ] && [ ! -f "$T/cmd" ]
check "refuses an unknown strategy" $?
run STRATEGY=dflash2 DFLASH_DIR="$T/none"; rc=$?
[ "$rc" != 0 ] && [ ! -f "$T/cmd" ] && grep -q "no checkpoint at $T/none" "$T/out"
check "refuses DFlash2 without the draft" $?
run LORA=justaname; rc=$?
[ "$rc" != 0 ] && [ ! -f "$T/cmd" ]
check "refuses a LORA item that is not NAME=DIR" $?

# What 01-install.sh reads from the profile
# shellcheck disable=SC2016  # expanded by the inner bash
inst='. "$0/scripts/lib/config.sh"; echo "$SGLANG_VERSION|$SGLANG_INDEX|${SGLANG_CONSTRAINTS-HOLD}"'
got="$(env -u SGLANG_CONSTRAINTS -u SGLANG_INDEX -u SGLANG_VERSION PROFILE=qwen4-35b bash -c "$inst" "$ROOT")"
[ "$got" = "1.0.1|https://download.pytorch.org/whl/cu134|" ]
check "install: SGLang 1.0.1, the cu134 index, the CUDA 13.0 hold dropped ($got)" $?
got="$(env -u SGLANG_CONSTRAINTS -u SGLANG_INDEX -u SGLANG_VERSION PROFILE=qwen3.8-27b bash -c "$inst" "$ROOT")"
[ "${got##*|}" = HOLD ]
check "install: other profiles keep the hold ($got)" $?

if [ "$fails" = 0 ]; then echo "all ok"; else echo "$fails failed"; exit 1; fi
