# shellcheck shell=bash disable=SC2034  # read by the scripts in this directory
# Shared settings for Qwen/Qwen4-35B-A3B on SGLang in LMSYS's qwen4 container.
# Qwen4 (model_type qwen4_moe) is not in an SGLang release or in main on
# 2026-12-03; the cookbook names lmsysorg/sglang:qwen4 (multi-arch), so this
# directory runs it, pinned by digest, with the cookbook's DGX Spark recipe as
# knobs, as ../sglang-inkling/ and ../sglang-gigachat4/ run theirs.
# Source it, don't run it. Every value is "${VAR:-default}":
#   STRATEGY=dflash2 WEIGHTS=fp8 ./serve.sh

Q4_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# The container. image.lock (committed) pins the build by its index digest:
# Docker Hub showed a574b8c4d271... (arm64 manifest ee7b5f2e97a6..., 16.3 GB
# compressed), pushed 2026-12-04 02:08 UTC. IMAGE_DIGEST in the shell wins.
IMAGE="${IMAGE:-lmsysorg/sglang}"
IMAGE_TAG="${IMAGE_TAG:-qwen4}"
if [ -z "${IMAGE_DIGEST:-}" ] && [ -f "$Q4_ROOT/image.lock" ]; then
  IMAGE_DIGEST="$(tr -d '[:space:]' < "$Q4_ROOT/image.lock")"
fi
IMAGE_DIGEST="${IMAGE_DIGEST:-}"
EXPECT_PREFIX="${EXPECT_PREFIX-a574b8c4d271}"
image_ref() {
  if [ -n "$IMAGE_DIGEST" ]; then echo "$IMAGE@$IMAGE_DIGEST"; else echo "$IMAGE:$IMAGE_TAG"; fi
}
CONTAINER_NAME="${CONTAINER_NAME:-gb10-sglang-qwen4}"
MEM_PREP="${MEM_PREP:-1}"

# The weights, the cookbook's three for DGX Spark (sizes with the n-gram PLE table):
#   fp8    Qwen/Qwen4-35B-A3B-FP8 (~56 GiB, PLE ~19 GiB, kept in unified memory),
#          --mem-fraction-static 0.60 (0.65 with DFlash2)
#   nvfp4  RadixArk/Qwen4-35B-A3B-NVFP4 (46.9 GB = ~44 GiB: routed experts
#          NVFP4 W4A4, PLE table FP8, the rest BF16 incl. MTP and vision;
#          ModelOpt 0.48; PLE in GPU memory, --no-ple-offload-embedding), 0.65.
#          Revision: b5e5f103 (2026-12-07), Qwen's updated MTP weights ("1207",
#          shards 10-11), chat template and encoder; the first release 7d83fac
#          (2026-12-03) has the old MTP head:
#            hf download RadixArk/Qwen4-35B-A3B-NVFP4 \
#              --revision b5e5f103d0413640b83981af5b9cb932fd0e6d53 \
#              --local-dir /models/RadixArk/Qwen4-35B-A3B-NVFP4
#   nvidia NVIDIA's NVFP4 of the same layout (nvidia/Qwen4-35B-A3B-NVFP4, 46.9 GB, ModelOpt;
#          the same 124,267 tensors and quantized layers as RadixArk's, its own calibration;
#          its card: GPQA 86.7 / IFBench 52.6 / SciCode 46.3 / Terminal-Bench 85.7 against
#          BF16's 86.5 / 51.9 / 45.6 / 83.7, temperature 1). Everything for nvfp4 applies.
#            hf download nvidia/Qwen4-35B-A3B-NVFP4 \
#              --revision 00b1f612ea8c24739c2fc38d010d92ce54349e22 \
#              --local-dir /models/nvidia/Qwen4-35B-A3B-NVFP4
#   bf16   Qwen/Qwen4-35B-A3B (~106 GiB, PLE ~38 GiB mapped from NVMe,
#          --ple-offload-backend file), 0.70
# Download the one you serve, e.g. FP8 at 96ea0a85 (2026-12-08: Qwen's updated
# MTP weights "1207"; the measurements of 2026-12-04 ran 4d35041, the old head):
#   ../scripts/mem-prep.sh idle && hf download Qwen/Qwen4-35B-A3B-FP8 \
#     --revision 96ea0a8503cae69ab63ba4710bce595e50d2998e \
#     --local-dir /models/Qwen/Qwen4-35B-A3B-FP8
# Over an older download, the same command fetches only the files that changed.
# Apache-2.0. Mounted at the same path, read-only.
# Default nvfp4 since 2026-12-24: with FP8 for its BF16 layers (FP8_*, auto below) and MTP it
# is the fastest here (128.8 code / 83.0 Russian / 87.2 English tok/s against 65 / 47 / 51 on
# fp8) at HumanEval 93.9% thinking off. WEIGHTS=fp8 for ABLATE (it needs 8-bit experts).
WEIGHTS="${WEIGHTS:-nvfp4}"
case "$WEIGHTS" in
  fp8) MODEL_DIR="${MODEL_DIR:-/models/Qwen/Qwen4-35B-A3B-FP8}" ;;
  nvfp4) MODEL_DIR="${MODEL_DIR:-/models/RadixArk/Qwen4-35B-A3B-NVFP4}" ;;
  nvidia) MODEL_DIR="${MODEL_DIR:-/models/nvidia/Qwen4-35B-A3B-NVFP4}" ;;
  bf16) MODEL_DIR="${MODEL_DIR:-/models/Qwen/Qwen4-35B-A3B}" ;;
  *) echo "WEIGHTS must be fp8, nvfp4, nvidia or bf16, not '$WEIGHTS'" >&2; exit 2 ;;
esac
# The checkpoint's format: nvidia is an nvfp4 for everything below.
WEIGHTS_FORMAT="$WEIGHTS"; [ "$WEIGHTS" = nvidia ] && WEIGHTS_FORMAT=nvfp4
MODEL_RO="${MODEL_RO:-1}"

CACHE_DIR="${CACHE_DIR:-$HOME/.cache/gb10-sglang-qwen4}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8888}"
API_KEY="${API_KEY:-}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen4-35b}"

# Speculative decoding, the cookbook's strategies:
#   mtp      the in-checkpoint MTP head, NEXTN 3 steps / top-1 / 4 verified, the
#            cookbook's. With the updated head (1207, NVFP4, 2026-12-24) it beats
#            2/1/3 on code (93.2 against 83.0 tok/s, accepting 3.0-3.6 of 4) and is
#            level on prose (61.3 / 63.2 against 60.5 / 64.2). On the old head 2/1/3
#            had won by 3-6% on prose (MTP_STEPS=2 MTP_DRAFT_TOKENS=3 for it).
#   dflash2  RadixArk/Qwen4-35B-A3B-Dflash2 (block 8, BF16 draft KV, block
#            verification); fp8 / nvfp4 only. Once (weights unchanged since
#            the first commit):
#              hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8 \
#                --local-dir /models/RadixArk/Qwen4-35B-A3B-Dflash2
#   off      plain decode
STRATEGY="${STRATEGY:-mtp}"
MTP_STEPS="${MTP_STEPS:-3}"
MTP_DRAFT_TOKENS="${MTP_DRAFT_TOKENS:-4}"
DRAFT_DIR="${DRAFT_DIR:-/models/RadixArk/Qwen4-35B-A3B-Dflash2}"
DFLASH_BLOCK="${DFLASH_BLOCK:-8}"

# Draft vocabulary (MTP only): --speculative-token-map. Qwen4's tokenizer is
# Qwen3.8-Flash-Next's (byte for byte: the same 248,044 ids, merges and added
# tokens), so that model's lists apply as they are:
#   ru   ../vllm-flash-ar/src/draft_vocab_ru_65536.npy (49,152 English / code ids
#        + 16,384 Russian ones; on Flash-Next it lifted Russian prose)
#   en   ../models/vocab/qwen3.8-flash-next-draft-vocab-65536.pt (English / code)
#   <file>  a .json from ../bench/draft_vocab.py, an .npy or a .pt list
#   auto with STRATEGY=mtp: draft-vocab-32768.json here (Qwen4's own list, see
#        below) when it exists, else ru; off with other strategies (default)
#   0    off
# The target verifies against the full vocabulary, so answers do not change.
# Why it pays here: the MTP draft shares the 248,320-row BF16 head (1.0 GB read
# per draft step, 3 steps a round); 65,536 rows read 0.27 GB. Measured
# (2026-12-04, FP8, MTP 3/1/4, one stream, thinking off): ru 65.4 / 46.7 /
# 48.7 tok/s code / Russian / English against 52.7 / 37.1 / 40.7 without a list
# (+24% / +26% / +20%).
# Qwen4's own list, from this model's answers with the server up (~10 min;
# --counts keeps the tally, so other sizes need no second run):
#   python3 ../bench/draft_vocab.py --tokenizer $MODEL_DIR/tokenizer-compat/tokenizer.json \
#     --out draft-vocab-{n}.json --n 24576 32768 49152 65536 --rounds 6 \
#     --counts draft-vocab-counts.json --compare ../vllm-flash-ar/src/draft_vocab_ru_65536.npy
DRAFT_VOCAB="${DRAFT_VOCAB:-auto}"
DRAFT_VOCAB_OWN="${DRAFT_VOCAB_OWN:-$Q4_ROOT/draft-vocab-32768.json}"

# LoRA adapters on the target, chosen per request (SGLang's multi-LoRA): a
# request for "<SERVED_MODEL_NAME>:<name>" gets that adapter, the plain name the
# stock model. Space- or comma-separated:
#   NAME=DIR  a PEFT adapter (adapter_config.json + adapter_model.safetensors)
#   random    a rank-16 random adapter for this checkpoint's attention and GDN
#             modules (../scripts/random-lora.py, written once into
#             CACHE_DIR by the container): answers should change a little
#   zero      the same with B = 0: answers must stay byte-identical
# then ../bench/lora_check.py. Train on transformers' names (>= 5.26.0 has
# qwen4_moe): on Qwen's FP8 checkpoint only the routed experts and the PLE table
# are FP8, the attention / GDN weights an adapter targets are the
# BF16 originals. Unknown here: which modules SGLang's qwen4 accepts (strict
# loading says), and LoRA together with the MTP / DFlash2 draft (STRATEGY=off if
# it refuses).
# SGLang's qwen4 image wires LoRA for Qwen4 only halfway: two fixes are made here
# (README, LoRA): patches/sglang_qwen4_lora.py gives the Qwen4 class Qwen 3.5's
# LoRA dims (LORA_PATCH=1, applied in the container when LORA is set), and an
# adapter with transformers' GDN names (in_proj_qkv + in_proj_z) is rewritten
# to SGLang's in_proj_qkvz by ../scripts/lora-fuse-gdn.py (exact, twice the rank).
LORA="${LORA:-}"
LORA_PATCH="${LORA_PATCH:-1}"

# ABLATE: abliteration, applied to the checkpoint's tensors as SGLang loads them
# (patches/gb10_qwen4_ablate.py, hooked into Qwen4ExpForConditionalGeneration
# by patches/sglang_qwen4_ablate_hook.py); the files on disk stay as they are,
# every request of the server is answered by the edited model, the MTP / DFlash2
# draft is not edited. The edit is an "edit basis" (yanauto/Qwen4-35B-A3B-Heretic,
# Apache-2.0): per layer 8..33 a rank-3 refusal subspace B; each writer into the
# residual stream gets W' = W - a B B^T W with every input column back to its
# old norm (attention outputs a = 1.31-1.60; the shared expert untouched; each
# routed expert its own a, 0.16-3.60). BF16 tensors (the attention writers in
# the FP8 checkpoint) are edited exactly as its apply_edit_basis.py; FP8
# experts are dequantized, edited and requantized (~2% FP8 rounding of the
# edited weight). Its card: refusals StrongREJECT 99% -> 2%, AdvBench thinking
# 96% -> 12%; MMLU 77.2 -> 72.0, MMLU-Pro 50.7 -> 49.3, HumanEval 92.1 -> 94.5;
# KL 0.44 (thinking off). Directions from English and Chinese prompts: measure
# Russian. ABLATE=1 takes it, downloaded once (670 KB):
#   hf download yanauto/Qwen4-35B-A3B-Heretic edit_basis.safetensors \
#     --revision dbf507377795c4c67242b4b1b5aa64e34f2c9688 \
#     --local-dir /models/yanauto/Qwen4-35B-A3B-Heretic
# ABLATE=<path> another file of this format (e.g. its edit_basis_v2.safetensors).
# ABLATE_ALPHA multiplies every strength (1 = as published). FP8 and BF16
# weights; not NVFP4 (its experts are 4-bit).
ABLATE="${ABLATE:-}"
ABLATE_FILE_DEFAULT="${ABLATE_FILE_DEFAULT:-/models/yanauto/Qwen4-35B-A3B-Heretic/edit_basis.safetensors}"
ABLATE_ALPHA="${ABLATE_ALPHA:-1.0}"
LORA_RANDOM_RANK="${LORA_RANDOM_RANK:-16}"
# Rank buffers are sized for the largest adapter at boot; set it, with
# LORA_TARGETS, to load bigger ones later through /load_lora_adapter.
LORA_MAX_RANK="${LORA_MAX_RANK:-}"
LORA_TARGETS="${LORA_TARGETS:-}"
# --max-loras-per-batch (SGLang: 8): adapters served in one batch, each with its
# own buffer slot; matters for adapters on gate/up/down (routed-expert buffers).
LORA_PER_BATCH="${LORA_PER_BATCH:-}"
LORA_BACKEND="${LORA_BACKEND:-csgmv}"
# --lora-strict-loading: an adapter whose names or shapes do not match fails the
# boot instead of serving the stock model under its name.
LORA_STRICT="${LORA_STRICT:-1}"

# The GDN layers: the cookbook's FlashInfer kernels for prefill and decode, the
# recurrent state kept in bfloat16 (the model config says float32). SSM_DTYPE=
# float32 keeps it as the config has it; FlashInfer's decode then cannot run
# (SGLang: bfloat16 only on SM100+), so decode moves to triton by itself.
# GDN_PREFILL / GDN_DECODE: flashinfer or triton.
SSM_DTYPE="${SSM_DTYPE:-bfloat16}"
GDN_PREFILL="${GDN_PREFILL:-flashinfer}"
GDN_DECODE="${GDN_DECODE:-flashinfer}"
# MOE_BACKEND: --moe-runner-backend; empty = SGLang's choice (Marlin for NVFP4 on GB10: FP4
# weights, BF16 math). flashinfer_cutlass runs the NVFP4 experts on the FP4 tensor cores (W4A4,
# as the checkpoint was calibrated): measured 2026-12-24 prefill 4,286 / 4,499 / 4,074 tok/s at
# 8K / 32K / 100K against 3,520 / 4,036 / 3,666 (+11-22%), decode 120.1 / 82.5 / 87.2 against
# 125.2 / 84.1 / 87.5 (code -4%). FlashInfer's CuTe-DSL runner does not start on GB10 (sojufx).
# With FP8_SIDE_PREFILL=w8a8 (the default since): prefill 4,527 / 4,645 / 4,207 (+15-29%),
# decode level (121.6-124.5 / 79.9-83.5 / 86.3-89.6), HumanEval thinking on 96.3% (158/164;
# 97.5% without 2 cut at 16,384) against 97.6% on Marlin: inside one run's noise.
# auto (the default): flashinfer_cutlass with NVFP4 weights and no adapter (MoE LoRA has no
# CUTLASS base GEMM), SGLang's choice otherwise; empty = SGLang's.
MOE_BACKEND="${MOE_BACKEND-auto}"

# --kv-cache-dtype for the 10 QSA layers. fp8_e4m3 (default since 2026-12-24): measured at
# 262K, bench/needle.py recalled 8/8 facts at 253K tokens (5-95% depth), the pool holds ~1.27M
# tokens (~5 streams of 254K at mem 0.65), decode level with bf16 (125.2 / 84.1 / 87.5 tok/s
# against 128.8 / 83.0 / 87.2, MTP + FP8 hooks). bf16: the KV is small here
# (2 KV heads x 256 x K and V x 10 layers = ~20 KB a token in BF16, ~5 GB for
# 256K tokens), so a 4-bit cache saves little and risks quality on long
# contexts. "auto" is the image's own choice: SGLang's qwen4 branch turns auto
# into fp4_e4m3_block16 on Blackwell unless the draft names its own KV dtype
# (arg_groups/model_overrides/qwen4_exp.py), so MTP ran FP4 KV and DFlash2
# (--speculative-draft-kv-cache-dtype bf16) BF16. fp8_e4m3 halves bf16's.
KV_DTYPE="${KV_DTYPE:-fp8_e4m3}"

# --mem-fraction-static; empty = the cookbook's value for WEIGHTS and STRATEGY.
MEM_FRACTION="${MEM_FRACTION:-}"
MAX_RUNNING="${MAX_RUNNING:-}"
# The context: 262144 by default (needle 8/8 at 253K, above); empty = the model's 1M (the
# KV pool sets what fits).
CONTEXT_LENGTH="${CONTEXT_LENGTH-262144}"
PREFILL_DECODE_INTERVAL="${PREFILL_DECODE_INTERVAL-1}"
CHUNKED_PREFILL="${CHUNKED_PREFILL:-}"
# Image and video input (the vision tower); 0 = text only.
MULTIMODAL="${MULTIMODAL:-1}"
REASONING_PARSER="${REASONING_PARSER-qwen4}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER-qwen4}"

# sojufx's flags (github.com/sojufx/Qwen4-35B-A3B-NVFP4-DGX-Spark-Recipe, Apache-2.0;
# measured there on this image's SGLang build, NVFP4 + DFlash2: 182 tok/s code, 79
# English prose, one stream, sparkDash). Each one a knob, on by default; 0 = off.
# REPLAYSSM: --enable-linear-replayssm-spec, the GDN layers verify drafted tokens
#   by replaying a short window of inputs instead of a state snapshot per draft
#   position. There: +5% code / -4% prose at 1 stream, +12% / +16% at 4.
REPLAYSSM="${REPLAYSSM:-1}"
# The prefix (radix) cache, on in SGLang by default; for an agent's next turn
# only the new part is processed (there: 48K-token history, TTFT 11.5 s -> 0.12 s).
# MAMBA_TRACK: --mamba-track-interval, GDN state checkpoints every N tokens
#   (SGLang 256; there 256 cost ~7% prose decode at 1 stream, 1024 nothing).
# CACHE_LEVEL: --hybrid-cache-checkpoints-level, 3 also checkpoints the GDN state
#   at prefill chunk boundaries, so an identical resend is reused (SGLang 2).
# Empty = SGLang's own.
MAMBA_TRACK="${MAMBA_TRACK-1024}"
CACHE_LEVEL="${CACHE_LEVEL-3}"
# CACHE_REPORT: --enable-cache-report, usage.prompt_tokens_details.cached_tokens.
CACHE_REPORT="${CACHE_REPORT:-1}"
# SLEEP_ON_IDLE: --sleep-on-idle, the scheduler stops busy-polling a CPU core
#   between requests (there: ~100% -> ~2% of a core, no decode loss measured).
SLEEP_ON_IDLE="${SLEEP_ON_IDLE:-1}"
# STRICT_THINKING: --enable-strict-thinking, so a per-request thinking budget
#   ("custom_params": {"thinking_budget": N}) is enforced; without it SGLang
#   ignores the budget. Requests without one are not capped.
STRICT_THINKING="${STRICT_THINKING:-1}"
# ARCH_ENV: TORCH_CUDA_ARCH_LIST / FLASHINFER_CUDA_ARCH_LIST 12.1a and
#   CUTE_DSL_ARCH sm_121a for the kernels compiled at first use.
ARCH_ENV="${ARCH_ENV:-1}"
# IMAGE_FIX: SGLang's Qwen VL processor also takes the literal text "<image>"
#   (a legacy /generate sentinel) for an image; a chat that ever contains it (an
#   SVG, HTML, docs) then has more placeholders than images, and the next
#   request with a real image fails with HTTP 400. patches/sglang_qwen_image_alias.py
#   drops that alternative (real images use Qwen's vision tokens). Our own
#   patch, after sojufx's scripts/sglang_image_fix.py. With MULTIMODAL=1 only.
IMAGE_FIX="${IMAGE_FIX:-1}"
# GEMV_FIX: few-row BF16 GEMMs that go through SGLang's bf16_gemm_dispatch run on
#   SGLang's own SM12x Triton GEMV instead of cuBLAS (patches/sglang_sm12x_gemv_dispatch.py).
#   That is Qwen4's fused GDN input projection [12352 x 2048]: in the DFlash2 decode
#   profile cuBLAS ran it at ~106 GB/s, 30 calls a round, ~15 ms of 45.7; the GEMV reads
#   the other layers at ~236 GB/s. Same weights (lossless; the last bit can differ, as
#   between cuBLAS kernels). Measured 2026-12-24: no change, since that projection was at
#   the bandwidth on cuBLAS too (~215 us either way; the profile's average included the
#   lm_head). Off by default; 1 = on.
GEMV_FIX="${GEMV_FIX:-0}"
# FP8 weight-only for the layers the checkpoint keeps in BF16, at load, no new checkpoint
# (../patches/gb10_fp8_side.py, written for Qwen3.8-Flash-Next, the same qwen4_exp class:
# +21% decode there). The DFlash2 decode profile (README) has ~16 ms of a 45.7 ms round in
# those BF16 GEMMs and 8.7 ms in the two 248,320-row heads, all at the bandwidth already,
# so only fewer bytes make them faster. Lossy: check answers (../../scripts/run-humaneval.sh).
#   FP8_SIDE=1     GDN in_proj_qkvz / in_proj_ba / out_proj, attention qkv / o, the PLE key /
#                  value projections, the shared expert -> FP8 E4M3, a scale per output
#                  channel, SGLang's FP8 Marlin GEMM; the MTP draft's too (GB10_FP8_SIDE_MTP)
#   FP8_HEAD=1     the target's lm_head (and the MTP draft's) -> FP8 after the draft takes its
#                  copy; MTP only: the DFlash worker reads lm_head.weight as a BF16 matrix
#   FP8_DFLASH=1   the DFlash2 draft's MLPs and o_proj -> FP8 (it only proposes tokens: costs
#                  acceptance at worst, never correctness)
#   FP8_SIDE_PREFILL=w8a8  prefill-sized inputs of the large FP8 layers on FP8 W8A8
#                  (../patches/gb10_fp8_prefill.py); default marlin (every input on Marlin)
# auto (the default): on with WEIGHTS=nvfp4 and no adapter, each where its strategy allows it
# (FP8_SIDE always, FP8_HEAD with MTP, FP8_DFLASH with DFlash2); off otherwise (fp8 / bf16
# weights and adapters with these hooks are not measured). Measured 2026-12-24 on NVFP4: MTP
# +35-38% (128.8 / 83.0 / 87.2), DFlash2 +17-24% (134.2 / 49.0 / 68.3), HumanEval 93.9% with
# MTP, thinking off. 0 or 1 to force. The patches are import hooks
# (../patches/sitecustomize.py), mounted read-only into the container.
FP8_SIDE="${FP8_SIDE:-auto}"
FP8_HEAD="${FP8_HEAD:-auto}"
FP8_DFLASH="${FP8_DFLASH:-auto}"
# w8a8 by default since 2026-12-24 (+3-10% prefill alone; with MOE_BACKEND above); marlin
# for every input on Marlin.
FP8_SIDE_PREFILL="${FP8_SIDE_PREFILL:-w8a8}"
# CUDA_GRAPH_BS: --cuda-graph-max-bs-decode (sojufx: = MAX_RUNNING, 4); empty = SGLang's.
CUDA_GRAPH_BS="${CUDA_GRAPH_BS:-}"

# PROFILE=1: for ../bench/profile_decode.py (where a decode step's GPU time goes).
# This image opens /start_profile only with an admin API key: serve.sh makes one,
# saves it to CACHE_DIR/admin-api-key (mode 600, which profile_decode.py reads)
# and mounts PROFILE_DIR at the same path, so the server's traces land on the host.
PROFILE="${PROFILE:-0}"
PROFILE_DIR="${PROFILE_DIR:-/tmp/gb10-profile}"
ADMIN_API_KEY="${ADMIN_API_KEY:-}"

MIN_FREE_GIB="${MIN_FREE_GIB:-}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
EXTRA_ENV="${EXTRA_ENV:-}"

need_docker() {
  if ! command -v docker >/dev/null; then
    echo "docker not found (DGX OS ships it; sudo apt install docker.io otherwise)" >&2
    exit 1
  fi
  if ! docker info >/dev/null 2>&1; then
    echo "docker is installed but not usable by $(id -un): sudo usermod -aG docker $(id -un)," \
      "then log in again (or run with sudo)" >&2
    exit 1
  fi
}
