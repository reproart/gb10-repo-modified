# TODO

Open work, newest first. Each item says what is known and what decides it.

## Qwen4-35B-A3B FP4-Local (NVIDIA, QAD) on vLLM

`nvidia/Qwen4-35B-A3B-FP4-Local` (`fffdb878`, 2026-12-21, Apache-2.0), made for DGX Spark /
RTX PRO by quantization-aware distillation (QAD) from the BF16 model, not post-training
calibration alone:

| | FP4-Local | RadixArk / NVIDIA NVFP4 (served now) |
|---|---|---|
| routed experts | NVFP4 weights, BF16 activations (W4A16) | NVFP4 W4A4 |
| attention, GDN, shared expert, lm_head | MXFP8 (group 32) | BF16 (FP8 per channel at load with `FP8_*`) |
| PLE table | NVFP4 | FP8 |
| MTP | NVFP4 experts, rest BF16 / MXFP8 | BF16 |
| size | 34.3 GB | 46.6-46.9 GB |

Card (temperature 1, xhigh): GPQA 85.8 / IFBench 53.2 / MMMU-Pro 72.7 / SciCode 46.0 / AA-LCR
82.8 / Terminal-Bench 84.3, BF16 86.5 / 51.9 / 73.7 / 45.6 / 82.4 / 83.7. The checkpoint is
plain ModelOpt MIXED_PRECISION (`producer: quatrain`; 375 MXFP8 layers, 98 W4A16_NVFP4, the
PLE as NVFP4), GDN projections stored split (`in_proj_qkv`, `in_proj_z`, `in_proj_a`,
`in_proj_b`).

Speed: **no published figures** for this checkpoint (searched 2026-12-24: the card, NVIDIA's
local-ai-inference-recipes, the forums). What exists nearby:
- the same idea for Flash-Next (`vllm-b12x/`, 2026-10-16): FP4-Local on vLLM b12x against
  RadixArk + our FP8 patches on SGLang: decode 7-10% lower (60.7 against 65-67 tok/s), prefill
  +30-70% at long prompts, TTFT 2.5x lower, KV pool 2.4x larger;
- NVIDIA's DGX Spark vLLM recipe for Qwen4 uses RadixArk's NVFP4, not FP4-Local
  (`vllm/vllm-openai:qwen4`, MTP 3 with `draft_lm_head_quantization: nvfp4`, fp8 KV, marlin
  MoE): 75.0 tok/s mean decode on SPEED-Bench coding, one stream, thinking on, 8192 tokens
  out (their performance.yaml, 2026-12-12);
- here, NVFP4 + FP8 hooks + MTP on SGLang: 125-129 code / 83-84 Russian / 87 English, thinking
  off (`perf.py`).

How to run it on vLLM (the card's engines are HyperFlare and vLLM; its vLLM link for DGX Spark
points at the NVFP4 recipe above):
1. `vllm/vllm-openai:qwen4` (has Qwen4, ModelOpt mixed precision; NVIDIA's own Spark image):
   try `--quantization modelopt_mixed` on FP4-Local. Unknown: MXFP8 linears and W4A16 NVFP4
   MoE on SM121 in that build, the NVFP4 PLE table.
2. `eugr/spark-vllm-b12x` (what NVIDIA's FP4-Local recipes for Flash-Next and GLM use,
   `--load-format b12x --moe-backend b12x --linear-backend b12x`): its newest build is
   `nightly-20261102`, before Qwen4 (2026-12-03); wait for one with Qwen4.
3. For reference only: NVIDIA HyperFlare (Rust runtime, a prepared `gb10` core on the model's
   `gb10` branch, `flare run nvidia/Qwen4-35B-A3B-FP4-Local`).
4. SGLang 1.0.1 has the code paths (MXFP8 linear, W4A16_NVFP4 MoE, NVFP4 embedding); the split
   GDN names and the NVFP4 PLE shards are the open question.

Decides it: `perf.py`, `needle.py`, HumanEval thinking on, against the SGLang default.

## Qwen4: smaller items
- HumanEval without the FP8 hooks (`FP8_SIDE=0 FP8_HEAD=0 ./serve.sh`): what FP8 costs.
- Where Qwen4's prefill goes (`PROFILE=1`, `profile_decode.py --prefill 32768`): W8A8 for the
  dense layers gave only +2-3% (100K in 26.7 s, ~3,780 tok/s), so the rest is MoE, GDN,
  attention or PLE; then `CHUNKED_PREFILL=16384` against SGLang's 8192.
- The native profile (`models/qwen4-35b.sh`) with the FP8 hooks / FP8 KV on the Spark.
- A short-vocabulary DFlash2 draft head (lossless, ~+8% on code); FP8 hyper-connection mix
  (the module moved: `kernels/ops/gemm/hc_mix.py`).
- Commit `requirements/sglang-1.0.1-aarch64-py312.txt` from the Spark.

## Muse Glimmer
- The hooks pilot on the Spark: baseline eval -> collect -> `train/sft.sh` -> eval.
- A long-context benchmark (`needle.py` at 1M).
- `USE_HUB_KERNELS=0` for `vllm-muse-glimmer/train/run.sh`.

## Older
- Spark results for `reproart/stblarge` branch `claude/ds-subst` (ablate, subst, 1214).
- `vllm-nemochonk`; GigaChat4 DFlash2 tests.
