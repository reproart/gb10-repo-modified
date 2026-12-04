# Qwen4 35B-A3B on SGLang (LMSYS qwen4 container)

`Qwen/Qwen4-35B-A3B` (model type `qwen4_moe`) is a 35B MoE with ~3B active:
40 layers, Gated DeltaNet and QSA (Qwen's sparse attention) 3:1, hyper-
connections, an n-gram per-layer embedding table (PLE, ~20B parameters, read
at layer 2), an MTP head and a vision tower (images and video). Apache-2.0.
Three checkpoints fit a Spark:

| `WEIGHTS` | repository | size | PLE table | `--mem-fraction-static` |
|---|---|---|---|---|
| `fp8` (default) | `Qwen/Qwen4-35B-A3B-FP8` | ~56 GiB | ~19 GiB, kept in unified memory | 0.60 (0.65 with DFlash2) |
| `nvfp4` | `RadixArk/Qwen4-35B-A3B-NVFP4` | ~44 GiB | in GPU memory (`--no-ple-offload-embedding`) | 0.65 |
| `bf16` | `Qwen/Qwen4-35B-A3B` | ~106 GiB | ~38 GiB mapped from NVMe (`--ple-offload-backend file`) | 0.70 |

The model is not in an SGLang release or in main (2026-12-04); SGLang's
cookbook names `lmsysorg/sglang:qwen4` (multi-arch) and gives a DGX Spark
recipe. This directory runs that image, pinned by digest in `image.lock`
(`a574b8c4d271...`, pushed 2026-12-04 02:08 UTC), with the recipe as knobs,
as `../sglang-inkling/` and `../sglang-gigachat4/` run theirs. **Not run on a
Spark yet**: everything below is the cookbook's, not a measurement.

```bash
../scripts/mem-prep.sh idle && hf download Qwen/Qwen4-35B-A3B-FP8 \
  --revision 4d35041fcd017a5608bd83bb65388757919d029c \
  --local-dir /models/Qwen/Qwen4-35B-A3B-FP8
./pull.sh                        # the container (~16 GB compressed), the digest in image.lock
./serve.sh                       # FP8, MTP; http://<host>:8888/v1, "qwen4-35b"
python3 ../bench/perf.py --only decode decode-ru decode-en
DRAFT_VOCAB=ru ./serve.sh        # the MTP draft on Flash-Next's Russian-weighted list
```

One server at a time: `serve.sh` refuses next to the SGLang service or any
other model container, and they refuse next to it.

## The recipe

Every start passes the cookbook's common DGX Spark flags:
`--qsa-indexer-dtype fp8_e4m3`, `--linear-attn-prefill-backend flashinfer`,
`--linear-attn-decode-backend flashinfer`, `--mamba-ssm-dtype bfloat16`,
`--trust-remote-code`, `--reasoning-parser qwen4`, `--tool-call-parser qwen4`,
`--enable-multimodal` (`MULTIMODAL=0` for text only), plus this project's
`--enable-metrics`, `--served-model-name` and `--prefill-decode-interval 1`.

| `STRATEGY` | draft | flags |
|---|---|---|
| `mtp` (default) | the checkpoint's MTP head | `--speculative-algorithm NEXTN`, 3 steps / top-1 / 4 verified (`MTP_STEPS`, `MTP_DRAFT_TOKENS`) |
| `dflash2` | `RadixArk/Qwen4-35B-A3B-Dflash2` (fp8 / nvfp4 only) | `--speculative-algorithm DFLASH`, `--speculative-dflash-block-size 8`, `--speculative-draft-kv-cache-dtype bf16`, `--speculative-use-block-verification` |
| `off` | none | |

```bash
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir /models/RadixArk/Qwen4-35B-A3B-Dflash2
STRATEGY=dflash2 ./serve.sh
WEIGHTS=nvfp4 STRATEGY=dflash2 ./serve.sh
```

### The NVFP4 checkpoint

`RadixArk/Qwen4-35B-A3B-NVFP4` (Apache-2.0, a quantized derivative of Qwen's
release), at the revision this directory was written against:

```bash
../scripts/mem-prep.sh idle && hf download RadixArk/Qwen4-35B-A3B-NVFP4 \
  --revision 7d83fac3c8f038eebf69d6373e332853fb5001a7 \
  --local-dir /models/RadixArk/Qwen4-35B-A3B-NVFP4
WEIGHTS=nvfp4 ./serve.sh
```

- What is quantized (NVIDIA ModelOpt 0.48): the routed experts of all 40
  layers in NVFP4 W4A4 (group 16, FP8 block scales, static activation
  scales), the PLE n-gram table in FP8. Attention (GDN and QSA with its
  indexer), hyper-connections, shared experts, routers, embeddings, lm_head,
  the vision tower and the MTP head stay BF16; the KV cache is not quantized.
  46.9 GB in 11 shards.
- The card's numbers (2x GB300, TP=2, NEXTN 3/1/4, text only): GSM8K 98.5%
  vs BF16 99.0% (one problem of 200), AIME 2025 88.3% for both,
  Terminal-Bench 2.1 67.4%; MTP accepts 2.88 tokens a step on GSM8K, 2.42 on
  Terminal-Bench. No FP8 comparison, no speed in tokens/s, nothing on GB10.
- The card's command is for two GPUs and has no Spark flags; the cookbook's
  Spark recipe (what `serve.sh` passes: 0.65, `--no-ple-offload-embedding`)
  is the one used here. W4A4 experts run on GB10 in SGLang (the 27B's
  RadixArk NVFP4 does, `../models/qwen3.8-27b.sh`); this checkpoint has not.
- Sampling the card recommends with thinking: temperature 1.0, top_p 0.95,
  top_k 20, min_p 0.
- Why try it against FP8: ~12 GiB less memory (a larger KV pool or room for
  the DFlash2 draft) and fewer bytes read per expert at decode; the experts
  are W4A4, so a quality check (HumanEval, Russian answers) goes with the
  speed one.

`MEM_FRACTION` empty takes the table's value; `MEM_FRACTION=0.7` overrides it.
`CONTEXT_LENGTH`, `MAX_RUNNING`, `CHUNKED_PREFILL`, `EXTRA_ARGS` (appended
last, so they win) and `EXTRA_ENV` work as in the other directories.

## Draft vocabulary (`DRAFT_VOCAB`, MTP only)

Qwen4's tokenizer is Qwen3.8-Flash-Next's byte for byte (the same 248,044
ids, merges and added tokens; checked on the two `tokenizer.json` files), so
the lists built for Flash-Next apply unchanged. `serve.sh` turns the list into
the sorted id list SGLang's `--speculative-token-map` reads (`torch.save`, at
`/tmp/gb10-draft-vocab.pt` in the container) and logs `draft vocab: N ids`.

| `DRAFT_VOCAB` | list |
|---|---|
| `0` (default) | off |
| `ru` | `../vllm-flash-ar/src/draft_vocab_ru_65536.npy`: 49,152 English / code ids + 16,384 Russian ones (on Flash-Next it lifted Russian prose) |
| `en` | `../models/vocab/qwen3.8-flash-next-draft-vocab-65536.pt` (English / code) |
| `<file>` | a `.json` from `../bench/draft_vocab.py`, an `.npy` or a `.pt` list |

The target verifies against the full vocabulary, so answers do not change; a
token outside the list just cannot be drafted. Off by default until measured
here: on GigaChat 4 a 32K list gave +6-9% (`../sglang-gigachat4/README.md`).

## LoRA (`LORA`)

SGLang's multi-LoRA: `LORA="name=/path/to/adapter ..."` loads PEFT adapters
next to the stock model, and a request for `qwen4-35b:<name>` gets one (the
plain `qwen4-35b` is the stock model). Two built-in test adapters, written once
into `CACHE_DIR` by `../scripts/random-lora.py` inside the container, for the
modules a "hooks" adapter would train (attention q/k/v/o, GDN `in_proj_qkv`,
`in_proj_z`, `out_proj`, the shared expert; text layers only, not MTP or
vision):

```bash
LORA="random zero" STRATEGY=off ./serve.sh
python3 ../bench/lora_check.py     # random: answers change a little; zero: byte-identical
LORA="random zero" ./serve.sh      # the same with MTP, and lora_check's speed section
```

What this settles before any training: whether SGLang's `qwen4` loads
adapters with transformers' module names (strict loading fails the boot on a
mismatch; `LORA_TARGETS` / `LORA_STRICT=0` to dig), whether LoRA runs together
with the MTP draft, and what the LoRA kernels cost in decode speed.

For training: transformers 5.26.0 (2026-12-04) has `qwen4_moe` (GDN through
the hub's fla kernels with a PyTorch fallback, QSA as a top-k mask over SDPA,
the experts as a loop over 3-D tensors, gradient checkpointing). On Qwen's FP8
checkpoint only the routed experts and the PLE n-gram table are FP8
(`quantization_config.modules_to_not_convert` lists everything else), so the
weights such an adapter trains are the BF16 originals there, and FP8 is also
the base it would be served on.

## Unknowns

- Whether the image's kernels (QSA indexer, FlashInfer GDN, the PLE paths)
  run as the cookbook says on SM121; the cookbook's Spark numbers are its own.
- Which LoRA modules SGLang's qwen4 accepts, and LoRA with the drafts
  (`LORA=random`, above).
- Russian draft acceptance for MTP and DFlash2 (Flash-Next's DFlash2 lost
  most of its gain on Russian prose); `perf.py --only decode-ru` answers it.
- `image.lock` pins a moving tag's build of 2026-12-04; to move on purpose:
  `rm image.lock && EXPECT_PREFIX= ./pull.sh`.
