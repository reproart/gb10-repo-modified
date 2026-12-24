# shellcheck shell=bash disable=SC2034  # read by scripts/serve-sglang.sh and scripts/01-install.sh
# Profile: Qwen4-35B-A3B (35B MoE, ~3B active; GDN + QSA 3:1, hyper-connections,
# an n-gram PLE table, an MTP head, images and video) on one DGX Spark, on stock
# SGLang 1.0.1 installed natively (no Docker). The Docker lane with SGLang's
# day-0 image is ../sglang-qwen4/; this profile runs the same model on the first
# SGLang release that has it, with the same knobs where they apply.
#
#   ./serve.sh qwen4-35b install      once: SGLang 1.0.1 into its own venv
#   ./serve.sh qwen4-35b              NVFP4 + FP8 dense layers and heads, MTP 3/1/4, sojufx's flags
#   STRATEGY=dflash2 ./serve.sh qwen4-35b
#   WEIGHTS=fp8 ./serve.sh qwen4-35b
#
# SGLang 1.0.1 (2026-12-22) lists Qwen4-35B-A3B among its new models; its cookbook
# (docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx) covers DGX Spark, and its
# verified NVFP4 cell is this profile's MTP flags. Its aarch64 wheels exist for
# every dependency; sglang-kernel's aarch64 build carries sm_121a. Needs
# python3.12-dev (Python.h for Triton). Runs on driver 580 (2026-12-24): DFlash2
# 98.5 tok/s code / 40.2 Russian / 56.8 English, MTP 3/1/4 88.6 / 58.5 / 61.4;
# the Docker lane's day-0 image is 3-14% faster on the same flags (../README.md).
#
# CUDA: SGLang 1.0.1 needs PyTorch 2.15 built for CUDA 13.4 (download.pytorch.org
# cu134), and torch 2.15 needs nvJitLink 13.2 or newer, so the CUDA 13.0 hold of
# requirements/constraints-cuda130.txt cannot apply: this profile installs without
# it (SGLANG_CONSTRAINTS empty). DGX OS's driver 580 is CUDA 13.0. A CUDA 13.4
# PyTorch on that driver ran ../vllm-ling/ (checked 2026-11-24); what can fail is
# code compiled at run time to PTX newer than the driver (cudaErrorUnsupportedPtxVersion,
# as Marlin on ../vllm-nemochonk/). Kernels JIT-compiled by nvcc use the host's
# CUDA 13.0 toolkit (/usr/local/cuda first on PATH, scripts/serve-sglang.sh), so
# their cubins suit the driver. If boot fails on a PTX version, say so: that is
# the step this profile has not passed yet. The lock is resolved on the first
# install (requirements/sglang-1.0.1-aarch64-py312.txt); commit it once served.
SGLANG_VERSION="${SGLANG_VERSION:-1.0.1}"
SGLANG_INDEX="${SGLANG_INDEX-https://download.pytorch.org/whl/cu134}"
SGLANG_CONSTRAINTS="${SGLANG_CONSTRAINTS-}"

# Weights (Apache-2.0), downloaded once; pins are the 2026-12-07/08 revisions with
# Qwen's updated MTP weights ("1207"), chat template and encoder:
#   nvfp4  RadixArk/Qwen4-35B-A3B-NVFP4, ~44 GiB: routed experts NVFP4 W4A4, the
#          PLE table FP8 (kept in GPU memory, --no-ple-offload-embedding), the
#          rest BF16. The default.
#            hf download RadixArk/Qwen4-35B-A3B-NVFP4 --revision b5e5f103d0413640b83981af5b9cb932fd0e6d53 \
#              --local-dir /models/RadixArk/Qwen4-35B-A3B-NVFP4
#   nvidia nvidia/Qwen4-35B-A3B-NVFP4, the same layout as RadixArk's (its own calibration;
#          ../sglang-qwen4/config.sh has its card's scores); everything for nvfp4 applies.
#            hf download nvidia/Qwen4-35B-A3B-NVFP4 --revision 00b1f612ea8c24739c2fc38d010d92ce54349e22 \
#              --local-dir /models/nvidia/Qwen4-35B-A3B-NVFP4
#   fp8    Qwen/Qwen4-35B-A3B-FP8, ~56 GiB (PLE ~19 GiB in unified memory).
#            hf download Qwen/Qwen4-35B-A3B-FP8 --revision 96ea0a8503cae69ab63ba4710bce595e50d2998e \
#              --local-dir /models/Qwen/Qwen4-35B-A3B-FP8
# The DFlash2 draft (STRATEGY=dflash2), 0.8 GB:
#   hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8 \
#     --local-dir /models/RadixArk/Qwen4-35B-A3B-Dflash2
# The same directories as ../sglang-qwen4/ uses: one download serves both.
WEIGHTS="${WEIGHTS:-nvfp4}"
case "$WEIGHTS" in
  nvfp4) MODEL_DIR="${MODEL_DIR:-/models/RadixArk/Qwen4-35B-A3B-NVFP4}" ;;
  nvidia) MODEL_DIR="${MODEL_DIR:-/models/nvidia/Qwen4-35B-A3B-NVFP4}" ;;
  fp8) MODEL_DIR="${MODEL_DIR:-/models/Qwen/Qwen4-35B-A3B-FP8}" ;;
  *) echo "WEIGHTS must be nvfp4, nvidia or fp8, not '$WEIGHTS'" >&2; exit 2 ;;
esac
# The checkpoint's format: nvidia is an nvfp4 for everything below.
WEIGHTS_FORMAT="$WEIGHTS"; [ "$WEIGHTS" = nvidia ] && WEIGHTS_FORMAT=nvfp4
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen4-35b}"

# Speculative decoding:
#   mtp      the checkpoint's MTP head, NEXTN MTP_STEPS / top-1 / MTP_DRAFT_TOKENS,
#            3/1/4 (the cookbook's; with the updated head it beat 2/1/3 on code by
#            12% in ../sglang-qwen4/, prose level), with the draft vocabulary below.
#            The default (since 2026-12-24, as ../sglang-qwen4/).
#   dflash2  RadixArk's DFlash2 draft, block 8, BF16 draft KV, block verification
#            (sojufx's setup: 182 tok/s code / 79 English prose at one stream on
#            NVFP4, sparkDash, the day-0 image)
#   off      plain decode
# ../sglang-qwen4/ measured on NVFP4 with the FP8 hooks below (2026-12-24, one stream):
# MTP 3/1/4 128.8 tok/s code / 83.0 Russian / 87.2 English, DFlash2 134.2 / 49.0 / 68.3.
# MTP for prose and thinking (reasoning text is prose), DFlash2 only for bare code.
STRATEGY="${STRATEGY:-mtp}"
MTP_STEPS="${MTP_STEPS:-3}"
MTP_DRAFT_TOKENS="${MTP_DRAFT_TOKENS:-4}"
DFLASH_DIR="${DFLASH_DIR:-/models/RadixArk/Qwen4-35B-A3B-Dflash2}"
DFLASH_BLOCK="${DFLASH_BLOCK:-8}"
case "$STRATEGY" in
  dflash2) DRAFT_DIR="$DFLASH_DIR" ;;   # serve-sglang.sh checks its config.json
  mtp|off) DRAFT_DIR="" ;;
  *) echo "STRATEGY must be dflash2, mtp or off, not '$STRATEGY'" >&2; exit 2 ;;
esac

# MTP's draft vocabulary (--speculative-token-map): the MTP draft shares the
# 248,320-row BF16 head, a short list cuts what each draft step reads (measured
# in ../sglang-qwen4/: +24% code / +26% Russian). A .json from
# bench/draft_vocab.py, an .npy or a .pt list; written as SGLang's .pt at start.
# Default: ../sglang-qwen4/draft-vocab-32768.json, Qwen4's own list. 0 = off.
DRAFT_VOCAB="${DRAFT_VOCAB-$ROOT/sglang-qwen4/draft-vocab-32768.json}"

# sojufx's flags (github.com/sojufx/Qwen4-35B-A3B-NVFP4-DGX-Spark-Recipe, Apache-2.0),
# each on by default, 0 or empty = off; ../sglang-qwen4/config.sh explains each:
#   REPLAYSSM        --enable-linear-replayssm-spec (with a draft)
#   MAMBA_TRACK      --mamba-track-interval (GDN state checkpoints, SGLang 256)
#   CACHE_LEVEL      --hybrid-cache-checkpoints-level (SGLang 2)
#   SLEEP_ON_IDLE    --sleep-on-idle
#   STRICT_THINKING  --enable-strict-thinking (per-request thinking budgets enforced)
#   ARCH_ENV         TORCH_CUDA_ARCH_LIST / FLASHINFER_CUDA_ARCH_LIST 12.1a, CUTE_DSL_ARCH sm_121a
#   IMAGE_FIX        the text "<image>" stops counting as an image (patches/gb10_qwen4.py)
#   GEMV_FIX         few-row BF16 GEMMs of SGLang's bf16_gemm_dispatch (the GDN layers'
#                    fused input projection) on SGLang's SM12x GEMV instead of cuBLAS
#                    (patches/gb10_qwen4.py). Measured in ../sglang-qwen4/: no change
#                    (that projection is at the bandwidth on cuBLAS too); off by default
# (--enable-cache-report is on for every profile, scripts/serve-sglang.sh.)
REPLAYSSM="${REPLAYSSM:-1}"
MAMBA_TRACK="${MAMBA_TRACK-1024}"
CACHE_LEVEL="${CACHE_LEVEL-3}"
SLEEP_ON_IDLE="${SLEEP_ON_IDLE:-1}"
STRICT_THINKING="${STRICT_THINKING:-1}"
ARCH_ENV="${ARCH_ENV:-1}"
IMAGE_FIX="${IMAGE_FIX:-1}"
GEMV_FIX="${GEMV_FIX:-0}"

# FP8 weight-only for the layers the checkpoint keeps in BF16 (patches/gb10_fp8_side.py, as
# ../sglang-qwen4/config.sh explains): FP8_SIDE=1 the GDN / attention / PLE projections and the
# shared expert (and the MTP draft's), FP8_HEAD=1 the lm_heads (MTP only: the DFlash worker
# reads the BF16 head), FP8_DFLASH=1 the DFlash2 draft's MLPs and o_proj, FP8_SIDE_PREFILL=w8a8
# for prefill-sized inputs on FP8 W8A8. Lossy, but HumanEval 93.9% with MTP, thinking off
# (../sglang-qwen4/). auto (the default): on with WEIGHTS=nvfp4 and no adapter, each where
# its strategy allows it; resolved below, once LORA is known. 0 or 1 to force.
# The patch's anchors are in 1.0.1's sources too (qwen4_exp, qwen3_5's fused in_proj, FP8
# Marlin, the draft workers); on the Spark it is measured in the Docker lane only so far.
FP8_SIDE="${FP8_SIDE:-auto}"
FP8_HEAD="${FP8_HEAD:-auto}"
FP8_DFLASH="${FP8_DFLASH:-auto}"
FP8_SIDE_PREFILL="${FP8_SIDE_PREFILL:-w8a8}"

# The cookbook's DGX Spark cell: FlashInfer GDN, BF16 recurrent state, FP8 QSA
# indexer; mem 0.65 for NVFP4 (and FP8 + DFlash2), 0.60 for FP8 otherwise.
SSM_DTYPE="${SSM_DTYPE:-bfloat16}"
GDN_PREFILL="${GDN_PREFILL:-flashinfer}"
GDN_DECODE="${GDN_DECODE:-flashinfer}"
# MOE_BACKEND: --moe-runner-backend. auto (the default): flashinfer_cutlass with NVFP4 and no
# adapter (../sglang-qwen4/config.sh: with W8A8 prefill +15-29% prefill, decode level, HumanEval
# within noise; measured in the Docker lane), SGLang's choice otherwise; empty = SGLang's.
MOE_BACKEND="${MOE_BACKEND-auto}"
if [ "$WEIGHTS_FORMAT" = fp8 ] && [ "$STRATEGY" != dflash2 ]; then
  MEM_FRACTION="${MEM_FRACTION:-0.60}"
else
  MEM_FRACTION="${MEM_FRACTION:-0.65}"
fi
# The 10 QSA layers' KV: FP8 (~10 KB a token; bf16 ~20 KB); SGLang would pick FP4 on
# Blackwell. FP8 and a 262K window measured in ../sglang-qwen4/ (needle 8/8 at 253K, decode
# level with BF16); CONTEXT_LENGTH empty = the model's 1M.
KV_DTYPE="${KV_DTYPE:-fp8_e4m3}"
CONTEXT_LENGTH="${CONTEXT_LENGTH-262144}"
MAX_RUNNING="${MAX_RUNNING:-}"
CUDA_GRAPH_BS="${CUDA_GRAPH_BS:-}"
CHUNKED_PREFILL="${CHUNKED_PREFILL:-}"
PREFILL_DECODE_INTERVAL="${PREFILL_DECODE_INTERVAL-1}"
MULTIMODAL="${MULTIMODAL:-1}"
REASONING_PARSER="${REASONING_PARSER-qwen4}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER-qwen4}"

# LoRA adapters, chosen per request as "<SERVED_MODEL_NAME>:<name>": NAME=DIR, space- or
# comma-separated. An adapter with transformers' GDN names (in_proj_qkv + in_proj_z)
# is rewritten to SGLang's in_proj_qkvz at start (scripts/lora-fuse-gdn.py, exact,
# twice the rank) into $GB10_WORKDIR/qwen4-lora/<name>. The Qwen4 class gets its
# LoRA dimensions from patches/gb10_qwen4.py (LORA_PATCH=1).
LORA="${LORA:-}"
LORA_PATCH="${LORA_PATCH:-1}"
LORA_MAX_RANK="${LORA_MAX_RANK:-}"
LORA_TARGETS="${LORA_TARGETS:-}"
LORA_BACKEND="${LORA_BACKEND:-csgmv}"
LORA_STRICT="${LORA_STRICT:-1}"
LORA_PATHS=()     # filled by model_env

# FP8_* auto (above): fp8 / bf16 weights and adapters with these hooks are not measured.
fp8_auto=0
if [ "$WEIGHTS_FORMAT" = nvfp4 ]; then case "$LORA" in ''|0) fp8_auto=1 ;; esac; fi
if [ "$FP8_SIDE" = auto ]; then FP8_SIDE=$fp8_auto; fi
if [ "$MOE_BACKEND" = auto ]; then
  MOE_BACKEND=""; if [ "$fp8_auto" = 1 ]; then MOE_BACKEND=flashinfer_cutlass; fi
fi
if [ "$FP8_HEAD" = auto ]; then
  if [ "$STRATEGY" = mtp ]; then FP8_HEAD=$fp8_auto; else FP8_HEAD=0; fi
fi
if [ "$FP8_DFLASH" = auto ]; then
  if [ "$STRATEGY" = dflash2 ]; then FP8_DFLASH=$fp8_auto; else FP8_DFLASH=0; fi
fi
VOCAB_PT=""       # written by model_env

EXTRA_ARGS="${EXTRA_ARGS:-}"

qwen4_lora_env() {
  LORA_PATHS=()
  case "$LORA" in ''|0) return 0 ;; esac
  local item name dir out
  for item in ${LORA//,/ }; do
    case "$item" in
      *=*) name="${item%%=*}" dir="${item#*=}" ;;
      *) echo "LORA: '$item' is not NAME=DIR" >&2; exit 1 ;;
    esac
    case "$name" in ''|*:*|*/*) echo "LORA: bad adapter name '$name' (no ':' or '/')" >&2; exit 1 ;; esac
    [ -f "$dir/adapter_config.json" ] || { echo "LORA: no PEFT adapter (adapter_config.json) in $dir" >&2; exit 1; }
    dir="$(cd "$dir" && pwd)"
    if grep -q '"in_proj_qkv"\|"in_proj_z"\|\.in_proj_qkv"' "$dir/adapter_config.json"; then
      out="$GB10_WORKDIR/qwen4-lora/$name"
      rm -rf "$out"; mkdir -p "$out"
      "$VENV/bin/python" "$ROOT/scripts/lora-fuse-gdn.py" "$dir" "$out" | sed "s|^|LORA $name: |" >&2 || true
      [ -f "$out/adapter_config.json" ] || { echo "LORA: fusing $name's GDN projections failed" >&2; exit 1; }
      dir="$out"
    fi
    LORA_PATHS+=("$name=$dir")
  done
}

model_env() {
  if [ "$ARCH_ENV" = 1 ]; then
    export TORCH_CUDA_ARCH_LIST=12.1a FLASHINFER_CUDA_ARCH_LIST=12.1a CUTE_DSL_ARCH=sm_121a
  fi
  local hooks=0
  unset GB10_QWEN4_LORA GB10_QWEN_IMAGE_ALIAS GB10_QWEN4_GEMV
  unset GB10_FP8_SIDE GB10_FP8_SIDE_PREFILL GB10_FP8_SIDE_PREFILL_ROWS GB10_FP8_TARGET_HEAD GB10_FP8_DRAFT_HEAD GB10_FP8_DFLASH
  local v
  for v in FP8_SIDE FP8_HEAD FP8_DFLASH; do
    case "${!v}" in 0|1) ;; *) echo "$v must be 0 or 1, not '${!v}'" >&2; exit 2 ;; esac
  done
  case "$FP8_SIDE_PREFILL" in marlin|w8a8) ;; *) echo "FP8_SIDE_PREFILL must be marlin or w8a8" >&2; exit 2 ;; esac
  if [ "$FP8_HEAD" = 1 ] && [ "$STRATEGY" != mtp ]; then
    echo "FP8_HEAD=1 is for STRATEGY=mtp: the DFlash worker reads lm_head.weight as a BF16 matrix" >&2; exit 2
  fi
  if [ "$FP8_DFLASH" = 1 ] && [ "$STRATEGY" != dflash2 ]; then echo "FP8_DFLASH=1 is for STRATEGY=dflash2" >&2; exit 2; fi
  if [ "$FP8_SIDE" = 1 ]; then
    export GB10_FP8_SIDE=1 GB10_FP8_SIDE_PREFILL="$FP8_SIDE_PREFILL"; hooks=1
    [ "$FP8_SIDE_PREFILL" = w8a8 ] && export GB10_FP8_SIDE_PREFILL_ROWS=2048
  fi
  if [ "$FP8_HEAD" = 1 ]; then export GB10_FP8_TARGET_HEAD=1 GB10_FP8_DRAFT_HEAD=1; hooks=1; fi
  if [ "$FP8_DFLASH" = 1 ]; then export GB10_FP8_DFLASH=1; hooks=1; fi
  qwen4_lora_env
  if [ "${#LORA_PATHS[@]}" -gt 0 ] && [ "$LORA_PATCH" = 1 ]; then export GB10_QWEN4_LORA=1; hooks=1; fi
  if [ "$IMAGE_FIX" = 1 ] && [ "$MULTIMODAL" = 1 ]; then export GB10_QWEN_IMAGE_ALIAS=1; hooks=1; fi
  if [ "$GEMV_FIX" = 1 ]; then export GB10_QWEN4_GEMV=1; hooks=1; fi
  if [ "$hooks" = 1 ]; then
    case ":${PYTHONPATH:-}:" in
      *":$ROOT/patches:"*) ;;
      *) export PYTHONPATH="$ROOT/patches${PYTHONPATH:+:$PYTHONPATH}" ;;
    esac
  fi
  VOCAB_PT=""
  if [ "$STRATEGY" = mtp ] && [ -n "$DRAFT_VOCAB" ] && [ "$DRAFT_VOCAB" != 0 ]; then
    [ -f "$DRAFT_VOCAB" ] || { echo "DRAFT_VOCAB: no $DRAFT_VOCAB" >&2; exit 1; }
    mkdir -p "$GB10_WORKDIR/cache"
    VOCAB_PT="$GB10_WORKDIR/cache/qwen4-draft-vocab-$(md5sum < "$DRAFT_VOCAB" | cut -c1-12).pt"
    if [ ! -f "$VOCAB_PT" ]; then
      # SGLang's token map is a torch.save'd list of ids
      "$VENV/bin/python" - "$DRAFT_VOCAB" "$VOCAB_PT" <<'EOF' || { echo "DRAFT_VOCAB: could not convert $DRAFT_VOCAB" >&2; exit 1; }
import json, sys
import torch
p, out = sys.argv[1], sys.argv[2]
if p.endswith(".json"):
    ids = json.load(open(p))["ids"]
elif p.endswith(".npy"):
    import numpy
    ids = numpy.load(p).tolist()
else:
    ids = torch.load(p, weights_only=True)
torch.save(sorted({int(i) for i in ids}), out)
EOF
    fi
  fi
}

model_args() {
  args+=(
    --tp 1
    --qsa-indexer-dtype fp8_e4m3
    --linear-attn-prefill-backend "$GDN_PREFILL"
    --linear-attn-decode-backend "$GDN_DECODE"
    --mamba-ssm-dtype "$SSM_DTYPE"
  )
  [ "$WEIGHTS_FORMAT" = nvfp4 ] && args+=(--no-ple-offload-embedding)
  [ -n "$MOE_BACKEND" ] && args+=(--moe-runner-backend "$MOE_BACKEND")
  case "$STRATEGY" in
    dflash2)
      args+=(--speculative-algorithm DFLASH --speculative-draft-model-path "$DRAFT_DIR"
             --speculative-dflash-block-size "$DFLASH_BLOCK" --speculative-draft-kv-cache-dtype bf16
             --speculative-use-block-verification) ;;
    mtp)
      args+=(--speculative-algorithm NEXTN --speculative-num-steps "$MTP_STEPS"
             --speculative-eagle-topk 1 --speculative-num-draft-tokens "$MTP_DRAFT_TOKENS")
      [ -n "$VOCAB_PT" ] && args+=(--speculative-token-map "$VOCAB_PT") ;;
  esac
  [ "$REPLAYSSM" = 1 ] && [ "$STRATEGY" != off ] && args+=(--enable-linear-replayssm-spec)
  [ -n "$MAMBA_TRACK" ] && args+=(--mamba-track-interval "$MAMBA_TRACK")
  [ -n "$CACHE_LEVEL" ] && args+=(--hybrid-cache-checkpoints-level "$CACHE_LEVEL")
  [ "$SLEEP_ON_IDLE" = 1 ] && args+=(--sleep-on-idle)
  [ "$STRICT_THINKING" = 1 ] && args+=(--enable-strict-thinking)
  [ -n "$KV_DTYPE" ] && args+=(--kv-cache-dtype "$KV_DTYPE")
  [ -n "$MAX_RUNNING" ] && args+=(--max-running-requests "$MAX_RUNNING")
  [ -n "$CUDA_GRAPH_BS" ] && args+=(--cuda-graph-max-bs-decode "$CUDA_GRAPH_BS")
  [ -n "$CHUNKED_PREFILL" ] && args+=(--chunked-prefill-size "$CHUNKED_PREFILL")
  [ -n "$PREFILL_DECODE_INTERVAL" ] && [ "$PREFILL_DECODE_INTERVAL" != 0 ] &&
    args+=(--prefill-decode-interval "$PREFILL_DECODE_INTERVAL")
  [ "$MULTIMODAL" = 1 ] && args+=(--enable-multimodal)
  [ -n "$REASONING_PARSER" ] && args+=(--reasoning-parser "$REASONING_PARSER")
  [ -n "$TOOL_CALL_PARSER" ] && args+=(--tool-call-parser "$TOOL_CALL_PARSER")
  if [ "${#LORA_PATHS[@]}" -gt 0 ]; then
    args+=(--enable-lora --lora-paths "${LORA_PATHS[@]}" --lora-backend "$LORA_BACKEND")
    [ "$LORA_STRICT" = 1 ] && args+=(--lora-strict-loading)
    [ -n "$LORA_MAX_RANK" ] && args+=(--max-lora-rank "$LORA_MAX_RANK")
    local targets
    read -ra targets <<< "${LORA_TARGETS//,/ }"
    [ "${#targets[@]}" -gt 0 ] && args+=(--lora-target-modules "${targets[@]}")
  fi
  return 0
}

model_summary() {
  local spec
  case "$STRATEGY" in
    dflash2) spec="DFlash2 (block $DFLASH_BLOCK)" ;;
    mtp) spec="MTP (NEXTN $MTP_STEPS/1/$MTP_DRAFT_TOKENS${VOCAB_PT:+, draft vocab $(basename "$DRAFT_VOCAB")})" ;;
    *) spec="no draft" ;;
  esac
  printf '%s, %s; replayssm %s, GDN checkpoints every %s (level %s), sleep-on-idle %s, strict thinking %s, arch env %s, <image> fix %s, SM12x GEMV dispatch %s' \
    "$WEIGHTS" "$spec" "$([ "$REPLAYSSM" = 1 ] && [ "$STRATEGY" != off ] && echo on || echo off)" \
    "${MAMBA_TRACK:-default}" "${CACHE_LEVEL:-default}" "$SLEEP_ON_IDLE" "$STRICT_THINKING" "$ARCH_ENV" \
    "$([ -n "${GB10_QWEN_IMAGE_ALIAS:-}" ] && echo on || echo off)" "$GEMV_FIX"
  [ "$FP8_SIDE$FP8_HEAD$FP8_DFLASH" != 000 ] && printf '; FP8 side %s (prefill %s), heads %s, DFlash2 draft %s' \
    "$FP8_SIDE" "$FP8_SIDE_PREFILL" "$FP8_HEAD" "$FP8_DFLASH"
  printf '; MoE %s' "${MOE_BACKEND:-SGLang default}"
  [ "${#LORA_PATHS[@]}" -gt 0 ] && printf '; LoRA %s (model id %s:<adapter>)' \
    "$(printf '%s ' "${LORA_PATHS[@]%%=*}" | sed 's/ $//')" "$SERVED_MODEL_NAME"
  return 0
}
