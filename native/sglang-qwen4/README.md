# Qwen4 35B-A3B on SGLang (LMSYS qwen4 container)

Handbook in Russian (the model, our measurements, the manual, running it as a service):
[`../docs/qwen4-35b.md`](../docs/qwen4-35b.md). As a systemd service: `./install-service.sh`
(settings in `service.env`, from `service.env.example`; tested by `./test-install-service.sh`;
running on the Spark since 2026-12-25).

`Qwen/Qwen4-35B-A3B` (model type `qwen4_moe`) is a 35B MoE with ~3B active:
40 layers, Gated DeltaNet and QSA (Qwen's sparse attention) 3:1, hyper-
connections, an n-gram per-layer embedding table (PLE, ~20B parameters, read
at layer 2), an MTP head and a vision tower (images and video). Apache-2.0.
Three checkpoints fit a Spark:

| `WEIGHTS` | repository | size | PLE table | `--mem-fraction-static` |
|---|---|---|---|---|
| `fp8` | `Qwen/Qwen4-35B-A3B-FP8` | ~56 GiB | ~19 GiB, kept in unified memory | 0.60 (0.65 with DFlash2) |
| `nvfp4` (default since 2026-12-24, with the FP8 hooks below) | `RadixArk/Qwen4-35B-A3B-NVFP4` | ~44 GiB | in GPU memory (`--no-ple-offload-embedding`) | 0.65 |
| `nvidia` | `nvidia/Qwen4-35B-A3B-NVFP4` (`00b1f612`) | 46.9 GB | as nvfp4 | 0.65 |
| `bf16` | `Qwen/Qwen4-35B-A3B` | ~106 GiB | ~38 GiB mapped from NVMe (`--ple-offload-backend file`) | 0.70 |

`nvidia` is NVIDIA's NVFP4 of the same layout as RadixArk's (the same 124,267 tensors and
quantized layers, its own calibration), so everything for `nvfp4` (FP8 hooks, MTP, the draft
list) applies; its card has it level with or above BF16 (GPQA 86.7 / 86.5, IFBench 52.6 /
51.9, SciCode 46.3 / 45.6, Terminal-Bench 85.7 / 83.7, MMMU-Pro 73.4 / 73.7; temperature 1).
Measured 2026-12-24 against RadixArk's (both NVFP4 + FP8 hooks + MTP 3/1/4; NVIDIA's on FP8 KV,
RadixArk's HumanEval on BF16 KV, its `perf.py` on FP8 KV):

| | RadixArk `b5e5f103` | NVIDIA `00b1f612` |
|---|---|---|
| HumanEval, thinking on (`think`) | **97.6%** (160/164; 1 cut at 16,384) | 95.7% (157/164, 7 wrong, none cut) |
| HumanEval, thinking off | **93.9%** (154/164) | 93.3% (153/164) |
| decode, code / Russian / English | 125.2 / 84.1 / 87.5 | 126.4 / 84.3 / 87.0 |

The same speed (the same layout); on HumanEval NVIDIA's is 1-3 problems behind, inside what
one run of 164 can tell (one problem is 0.6 points), and not ahead as its card's benchmarks
suggested. RadixArk's stays the default; `WEIGHTS=nvidia` stays a knob.

SGLang 1.0.1 (2026-12-22) is the first release with the model (`../models/qwen4-35b.sh` runs it
natively). On 2026-12-04 it was in no release or main; SGLang's
cookbook names `lmsysorg/sglang:qwen4` (multi-arch) and gives a DGX Spark
recipe. This directory runs that image, pinned by digest in `image.lock`
(`a574b8c4d271...`, pushed 2026-12-04 02:08 UTC), with the recipe as knobs,
as `../sglang-inkling/` and `../sglang-gigachat4/` run theirs.

```bash
../scripts/mem-prep.sh idle && hf download Qwen/Qwen4-35B-A3B-FP8 \
  --revision 96ea0a8503cae69ab63ba4710bce595e50d2998e \
  --local-dir /models/Qwen/Qwen4-35B-A3B-FP8
./pull.sh                        # the container (~16 GB compressed), the digest in image.lock
./serve.sh                       # FP8, MTP + the ru draft vocabulary; http://<host>:8888/v1, "qwen4-35b"
python3 ../bench/perf.py --only decode decode-ru decode-en
```

## Measured

2026-12-04, FP8, MTP 3/1/4 unless the row says 2/1/3, `../bench/perf.py`, one stream, thinking off,
image `a574b8c4d271` (SGLang 0.5.24.dev1+gcd1dc28; it chose an FP4 KV cache,
`fp4_e4m3_block16`, see `KV_DTYPE`):

| | code | Russian prose | English prose |
|---|---|---|---|
| MTP, no list | 52.7 tok/s (accept 3.1) | 37.1 (1.7) | 40.7 (2.2) |
| MTP, `DRAFT_VOCAB=ru` (Flash-Next's 65K) | 65.4 (2.8) | 46.7 (2.0) | 48.7 (2.0) |
| MTP, own 49,152 list | 65.3 (2.9) | 47.2 (1.9) | 50.6 (1.9) |
| MTP, own 32,768 list (`auto`) | **65.0** (2.9) | **47.0** (2.0) | **51.4** (2.0) |
| DFlash2 (RadixArk, block 8, mem 0.65) | **91.4** (5.1) | 32.1 (1.6) | 39.9 (2.0) |
| MTP + own 32K list, thinking on | 64.8 (2.8) | **47.9** (1.9) | **50.2** (2.2) |
| DFlash2, thinking on | **89.0** (3.2-6.6) | 38.4 (1.6) | 44.0 (2.3) |
| MTP **2/1/3** + own 32K list, thinking on (the default until 2026-12-24) | 64.8 (2.5) | **50.9** (1.9) | **51.8** (2.0) |

A list pays for itself because the MTP draft shares the model's 248,320-row
BF16 head: 1.0 GB read per draft step, 3 steps a round, against 0.27 GB for
65,536 rows. Below that the size hardly matters: 65K, 49K and 32K are level
on code and Russian (run-to-run spread 63-68 / 44-48 tok/s), Qwen4's own
lists +4-6% on English. The head is no longer what a round waits for: ~45 ms
a round on code (65 tok/s at 2.9 tokens), of which reading the verify pass's
weights takes ~20. Next to the other lanes: GigaChat 4 (MTP + 32K list) 64.1 / 46.7 /
43.3, Flash-Next on vLLM 0.34 79.8 / 49.3 (Russian).

DFlash2 splits by text, as on Flash-Next and the 27B: on code it accepts ~5
tokens a round and decodes 91 tok/s (+40% on MTP, the fastest code on this
box's MoE lanes), on prose it accepts fewer than the MTP head (1.6 against 2.0
on Russian) with a dearer round (~50 ms, 8 tokens verified), so Russian drops
to 32 (-32%) and English to 40 (-22%). Answers are the same either way (the
target verifies), so the strategy is a choice per workload: `STRATEGY=dflash2`
for code, MTP (default) for prose and mixed use. With DFlash2 the image kept a
BF16 KV cache (`kv_cache_dtype=auto`). With thinking on, DFlash2 keeps its code
speed on the median (89, but 72-106 across prompts: the reasoning parts accept
3, the code parts 6) and gains on prose (reasoning text drafts better than the
answer). MTP is the same with thinking on as off. So, thinking on or off:
DFlash2 +37-40% on code, MTP +25-46% on Russian and +14-29% on English. Not
measured yet: NVFP4, HumanEval.

MTP 2 steps / 3 verified against the cookbook's 3 / 4 (thinking on): the same
on code (64.8, accepting 2.5 instead of 2.8 at a cheaper round), +6% on
Russian, +3% on English, as the head accepts ~2 tokens a round on prose and
the third draft step was mostly wasted. That was the old head; with the updated one 3/1/4 is the
default again (below).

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
| `mtp` (default) | the checkpoint's MTP head | `--speculative-algorithm NEXTN`, 3 steps / top-1 / 4 verified, the cookbook's (`MTP_STEPS`, `MTP_DRAFT_TOKENS`) |
| `dflash2` | `RadixArk/Qwen4-35B-A3B-Dflash2` (fp8 / nvfp4 only) | `--speculative-algorithm DFLASH`, `--speculative-dflash-block-size 8`, `--speculative-draft-kv-cache-dtype bf16`, `--speculative-use-block-verification` |
| `off` | none | |

```bash
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir /models/RadixArk/Qwen4-35B-A3B-Dflash2
STRATEGY=dflash2 ./serve.sh
WEIGHTS=nvfp4 STRATEGY=dflash2 ./serve.sh
```

### The NVFP4 checkpoint

`RadixArk/Qwen4-35B-A3B-NVFP4` (Apache-2.0, a quantized derivative of Qwen's
release), at b5e5f103 (2026-12-07, with Qwen's updated MTP head; the first release was 7d83fac):

```bash
../scripts/mem-prep.sh idle && hf download RadixArk/Qwen4-35B-A3B-NVFP4 \
  --revision b5e5f103d0413640b83981af5b9cb932fd0e6d53 \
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
`SSM_DTYPE` (bfloat16; `float32` as the model config has it, which moves GDN
decode to triton: FlashInfer's takes bfloat16 only), `GDN_PREFILL` /
`GDN_DECODE` (flashinfer or triton) set the GDN layers' state and kernels.
`KV_DTYPE` sets `--kv-cache-dtype`: `fp8_e4m3` by default since 2026-12-24 (measured below;
`bf16` ~20 KB a token, the image's own `auto` means FP4 with MTP, see `config.sh`).
`CONTEXT_LENGTH` is 262144 by default (empty: the model's 1M); `MAX_RUNNING`, `CHUNKED_PREFILL`, `EXTRA_ARGS` (appended
last, so they win) and `EXTRA_ENV` work as in the other directories.

## Draft vocabulary (`DRAFT_VOCAB`, MTP only)

Qwen4's tokenizer is Qwen3.8-Flash-Next's byte for byte (the same 248,044
ids, merges and added tokens; checked on the two `tokenizer.json` files), so
the lists built for Flash-Next apply unchanged. `serve.sh` turns the list into
the sorted id list SGLang's `--speculative-token-map` reads (`torch.save`, at
`/tmp/gb10-draft-vocab.pt` in the container) and logs `draft vocab: N ids`.

| `DRAFT_VOCAB` | list |
|---|---|
| `auto` (default) | with `STRATEGY=mtp`: `draft-vocab-32768.json` here when it exists, else `ru`; off otherwise |
| `0` | off |
| `ru` | `../vllm-flash-ar/src/draft_vocab_ru_65536.npy`: 49,152 English / code ids + 16,384 Russian ones |
| `en` | `../models/vocab/qwen3.8-flash-next-draft-vocab-65536.pt` (English / code) |
| `<file>` | a `.json` from `../bench/draft_vocab.py`, an `.npy` or a `.pt` list |

The target verifies against the full vocabulary, so answers do not change; a
token outside the list just cannot be drafted. Measured: +20-26% (above).

Qwen4's own list, from its answers (Russian / English prose and code, thinking
off and on), with the server up:

```bash
python3 ../bench/draft_vocab.py \
  --tokenizer /models/Qwen/Qwen4-35B-A3B-FP8/tokenizer-compat/tokenizer.json \
  --out draft-vocab-{n}.json --n 24576 32768 49152 65536 --rounds 6 \
  --counts draft-vocab-counts.json --compare ../vllm-flash-ar/src/draft_vocab_ru_65536.npy
# then, one server each: perf.py --only decode decode-ru decode-en
DRAFT_VOCAB=$PWD/draft-vocab-32768.json ./serve.sh
DRAFT_VOCAB=$PWD/draft-vocab-49152.json ./serve.sh
```

It prints each list's held-out coverage (the share of the model's tokens a
list can draft) next to the `ru` list's on the same answers. A smaller list
reads less of the head (32K rows: 0.13 GB a draft step, against 0.27 GB for
65K) but misses more tokens; the speed decides. `--counts` keeps the tally, so
another size is rebuilt in seconds (`GB10_MODEL=qwen4-35b`, no server). Once
`draft-vocab-32768.json` is here, `auto` takes it (`DRAFT_VOCAB_OWN` names
another file).

The committed `draft-vocab-32768.json` came from 337 answers (243,724 tokens,
21,081 distinct ids). Held-out coverage on that tally: 87.7% at 16K, 91.7% at
24K, 94.2% at 32K, 96.2% at 49K, 97.2% at 65K; Flash-Next's `ru` list 97.0%.
The 3 points the 32K list gives up cost no measurable speed (above): a token
the list misses is a rejected draft position, but such tokens are rare ones
the draft would seldom have guessed anyway.

## LoRA (`LORA`)

SGLang's multi-LoRA: `LORA="name=/path/to/adapter ..."` loads PEFT adapters
next to the stock model, and a request for `qwen4-35b:<name>` gets one (the
plain `qwen4-35b` is the stock model). Two built-in test adapters, written once
into `CACHE_DIR` by `../scripts/random-lora.py` inside the container, for the
modules a "hooks" adapter would train (attention q/k/v/o, GDN `in_proj_qkv`,
`in_proj_z`, `out_proj`; text layers only, not MTP or vision):

```bash
LORA="random zero" STRATEGY=off ./serve.sh
python3 ../bench/lora_check.py     # random: answers change a little; zero: byte-identical
LORA="random zero" ./serve.sh      # the same with MTP, and lora_check's speed section
```

Two fixes the image needs for this (made at each start when `LORA` is set):

- `patches/sglang_qwen4_lora.py` (`LORA_PATCH=1`). SGLang's
  `Qwen4ExpForConditionalGeneration` runs a Qwen 3.5 text model but does not
  pass on its `get_hidden_dim` / `supported_lora_modules`, as Qwen 3.5's own
  multimodal class does; the LoRA pool then fell back to a config default that
  knows neither the attention output gate nor the GDN projection, and the
  first boot failed with `get_hidden_dim not implemented for in_proj_qkv`. The
  patch adds the two (delegating to the text model), checked on the qwen4
  branch's source (b69214f).
- `../scripts/lora-fuse-gdn.py`. transformers and PEFT name the GDN input
  projections `in_proj_qkv` + `in_proj_z`; SGLang runs one `in_proj_qkvz` and
  takes a fused adapter only with one A for its four slices. Two adapters
  with their own A are that exactly at twice the rank (A = [A_qkv; A_z],
  B = block-diagonal), the other modules padded with zeros, alpha doubled:
  the same B A on every row (checked: difference 0). `serve.sh` rewrites any
  adapter whose `target_modules` name `in_proj_qkv` into
  `CACHE_DIR/lora/fused/<name>` and serves that (the log says so); the
  rank SGLang reports is the doubled one.

Not the shared expert: SGLang reads `gate_up_proj` + `down_proj` in an
adapter's targets as a LoRA on the MoE layers and sizes buffers for all 256
routed experts of all 40 layers per adapter slot (8 slots by default); with a
rank-16 adapter on the shared expert the first boot ran short by ~34 GB.
`serve.sh` warns about such adapters; `LORA_PER_BATCH=1` caps the slots.

First run (2026-12-04, FP8, `STRATEGY=off`, `LORA="random zero"`): both
adapters load and route (`/v1/models` lists them, an unknown one is refused);
`:random` changes the answers early and keeps them fluent; decode costs 3%
(34.5 -> 33.5 tok/s plain, the stock requests included). `:zero` also differed
from the stock answers, late (char 134-172) and mostly the same way `:random`
did, so likely greedy decoding not repeating bit for bit on a LoRA-enabled
server rather than the adapter; `lora_check.py` now asks the stock model twice
to tell.

Second run, with MTP (2/1/3, own 32K list): LoRA and the draft work together.
The stock model asked twice changed 5 of 5 answers itself (from char 6 to 120):
greedy decoding is not bit-exact on this server, so `:zero` differing is that,
not the adapter. Decode, 512 tokens: stock 67.8 / 52.1 tok/s code / Russian
(accept 2.80 / 2.10; a LoRA-enabled server costs stock requests nothing),
`:random` 65.5 / 49.6 (-3% / -5%), `:zero` 65.3 / 49.7, accept ~2.6 / ~1.9 for
both: the cost is the LoRA kernels, the random adapter moves the draft's hit
rate no more than the zero one.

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

## Abliteration (`ABLATE`)

```bash
hf download yanauto/Qwen4-35B-A3B-Heretic edit_basis.safetensors \
  --revision dbf507377795c4c67242b4b1b5aa64e34f2c9688 --local-dir /models/yanauto/Qwen4-35B-A3B-Heretic
ABLATE=1 ./serve.sh                    # ABLATE=<file> another basis; ABLATE_ALPHA=0.5 half the strength
```

The edit is yanauto's "Heretic" edit basis (Apache-2.0, 670 KB). Its
`apply_edit_basis.py` rebuilds that model's published BF16 weights from the stock
Qwen4. The edit covers layers 8–33:
- each layer has a rank-3 refusal subspace B, from English and Chinese prompts,
  thinking off and high;
- each writer into the residual stream gets `W' = W - a B B^T W`, then every
  input column is brought back to its old norm;
- the writers and their strengths: the attention output (GDN `out_proj`, QSA
  `o_proj`) with a = 1.31–1.60; the shared expert is untouched; every routed
  expert's `down_proj` has its own a, 0.16–3.60.

Because of the column rescaling this is not a projection of the outputs (the
GigaChat 4 lane hooks outputs), so `patches/gb10_qwen4_ablate.py` edits the
tensors in the checkpoint's stream as SGLang loads them; the files on disk do
not change.
- In the FP8 checkpoint the attention writers are BF16 and are edited exactly
  as the published script does.
- The routed experts are FP8 with 128×128 block scales: dequantized, edited in
  float32, quantized again with new block scales.

Checked here on CPU (`test_ablate_cpu.py`):
- the BF16 path matches the published formula bit for bit;
- FP8 weights and their scales are paired in either order;
- mtp.*, the vision tower and layers outside the edit are left alone;
- a checkpoint the edit does not fit is refused;
- the patch is applied once.

Checked on the real FP8 tensors, layer 20 (fetched from the Hub):
- the attention writers' column factors are 1.000–1.016;
- an edited FP8 expert is within 2.1–2.4% of the exact edit, while the edit
  itself changes the expert by 4–6%;
- the subspace's share drops from 0.038 to 0.015–0.018 (exactly 0.017–0.020).

Its card (BF16): StrongREJECT 99% → 2%, AdvBench with thinking 96% → 12%;
MMLU 77.2 → 72.0, MMLU-Pro 50.7 → 49.3, C-Eval 78.0 → 76.7, HumanEval
92.1 → 94.5; KL 0.44 with thinking off.

Not measured here yet:
- refusals in Russian (the directions come from English and Chinese);
- the MTP draft's acceptance on the edited model (the draft is not edited);
- the load time the edit adds (26 × 256 expert matrices).

## sojufx's flags, and the next measurement (2026-12-24)

[sojufx's recipe](https://github.com/sojufx/Qwen4-35B-A3B-NVFP4-DGX-Spark-Recipe) (Apache-2.0) runs
this image's SGLang build (0.5.24.dev1+gcd1dc28) on RadixArk's NVFP4 with the DFlash2 draft.
They report, with sparkDash, one stream, 400 tokens, thinking off:

| | code | English prose |
|---|---|---|
| `lossless`: stock image, no patches | 182 tok/s | 79 |
| `fastest`: MXFP8 dense layers and head, patches | 259 tok/s | 120 |
| here, FP8 (above, `perf.py`) | 91 (DFlash2) | 51 (MTP) |

The benchmarks differ, but not by 2x. What `lossless` adds over this directory, each now a knob
(`config.sh`), on by default:
- **`REPLAYSSM`** (`--enable-linear-replayssm-spec`): GDN verify by replaying a window of inputs
  instead of a state snapshot per draft position; there +12% code / +16% prose at 4 streams;
- **`MAMBA_TRACK=1024`, `CACHE_LEVEL=3`**: GDN checkpoints for the prefix cache every 1024 tokens
  (SGLang 256 cost them ~7% prose decode) and at prefill chunk boundaries; agent turns reuse
  their history (48K tokens: TTFT 11.5 s -> 0.12 s);
- **`CACHE_REPORT`, `SLEEP_ON_IDLE`, `STRICT_THINKING`**: `cached_tokens` in the usage, no
  busy-polling core between requests, per-request thinking budgets enforced;
- **`ARCH_ENV`**: 12.1a for the kernels compiled at first use;
- **`IMAGE_FIX`**: the text `<image>` in a chat no longer counts as an image
  (`patches/sglang_qwen_image_alias.py`, our own, after their `sglang_image_fix.py`).

The rest of their gain is the weights: NVFP4 experts read half the bytes of FP8. `fastest`
(MXFP8 conversion of the dense layers, patched SGLang files) is not taken over.

**The MTP head changed.** Qwen updated the MTP weights on 2026-12-07/08 ("1207"), with the chat
template and the encoder, in the FP8 and the NVFP4 repositories. The measurements above ran the
first releases. The pins are now FP8 `96ea0a85`, NVFP4 `b5e5f103`, DFlash2 `162f0a55` (its
weights are unchanged). `hf download` at the new revision over an older directory fetches only the
changed files.

```bash
../scripts/mem-prep.sh idle
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --revision b5e5f103d0413640b83981af5b9cb932fd0e6d53 --local-dir /models/RadixArk/Qwen4-35B-A3B-NVFP4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8 --local-dir /models/RadixArk/Qwen4-35B-A3B-Dflash2
hf download Qwen/Qwen4-35B-A3B-FP8 --revision 96ea0a8503cae69ab63ba4710bce595e50d2998e --local-dir /models/Qwen/Qwen4-35B-A3B-FP8
./test-lane.sh                                          # serve.sh against stubs (11 checks)
WEIGHTS=nvfp4 STRATEGY=dflash2 ./serve.sh               # sojufx's lossless setup
python3 ../bench/perf.py --only decode decode-ru decode-en
WEIGHTS=nvfp4 ./serve.sh                                # NVFP4, MTP with the new head
WEIGHTS=nvfp4 STRATEGY=dflash2 REPLAYSSM=0 ./serve.sh   # what ReplaySSM gives here
```

Measured 2026-12-24: NVFP4 at `b5e5f103` (the new MTP head), sojufx's flags on (the defaults),
`../bench/perf.py`, one stream, thinking off, BF16 KV, mem 0.65, against the FP8 rows above:

| | code | Russian prose | English prose |
|---|---|---|---|
| NVFP4, DFlash2 (block 8) | **120.6** tok/s (accept 5.1-5.7) | 42.3 (1.6-1.8) | 56.7 (2.2-2.3) |
| NVFP4, MTP 2/1/3 + own 32K list | 83.0 (2.6-2.9) | **60.5** (1.7-1.9) | **64.2** (1.8-2.0) |
| FP8, DFlash2 (2026-12-04) | 91.4 (5.1) | 32.1 (1.6) | 39.9 (2.0) |
| FP8, MTP + own 32K list (2026-12-04, old head) | 65.0 (2.9) | 47.0 (2.0) | 51.4 (2.0) |

- **NVFP4 is +28-42% on every row**, with acceptance about as before: the expert weights
  read half the bytes. Quality on this box is not measured yet (HumanEval).
- **The split by text stays:** DFlash2 for code (120.6 against 83.0), MTP for prose (Russian
  60.5 against 42.3, the fastest Russian of this box's MoE lanes; English 64.2 against 56.7).
- **Against sojufx's 182 / 79** (sparkDash, code / English, DFlash2) this is 121 / 57. A DFlash2
  round takes ~45 ms here (120.6 tok/s at ~5.4 accepted) against ~30 there. Not settled why.
  The DFlash2 server started with 28.5 GiB free, the page cache not dropped and memory not
  compacted (no passwordless sudo for `../scripts/mem-prep.sh`); the MTP one with 96.6 GiB free.
  Next: the DFlash2 row again after `../scripts/mem-prep.sh sudoers`, and `REPLAYSSM=0` for its
  share.
- **MTP accepts 2.6-2.9 of 3 on code:** 2 draft steps are the cap there.

Second round, the same day, every server started after `../scripts/mem-prep.sh` dropped the page
cache and compacted memory (118 GiB free, 87-93 GiB in 2 MiB+ blocks):

| | code | Russian prose | English prose |
|---|---|---|---|
| NVFP4, DFlash2 | 114.9 (4.9-5.3) | 42.1 (1.6-1.9) | 55.0 (2.0-2.1) |
| NVFP4, DFlash2, `REPLAYSSM=0` | 111.2 (4.5-5.5) | 40.8 (1.6-1.9) | 55.9 (2.2-2.8) |
| NVFP4, MTP **3/1/4** + own 32K list (the default since) | **93.2** (3.0-3.6) | **61.3** (2.0-2.3) | 63.2 (2.2) |

- **Memory state was not the gap:** with a clean start DFlash2 decodes 114.9 against 120.6;
  single-stream code spreads 107-130 between runs.
- **ReplaySSM:** +3% code and Russian at one stream, English level, about the spread. Kept on:
  sojufx measured its gain at 4 streams.
- **MTP 3/1/4 with the new head:** +12% code over 2/1/3 (accepting 3.0-3.6 of 4), prose level.
  It is the default now (`MTP_STEPS=2 MTP_DRAFT_TOKENS=3` goes back).
- **sojufx's 182 / 79 still stands apart** from 115 / 55. What is left that differs: their server
  shape (`MAX_RUNNING=4 CUDA_GRAPH_BS=4 CONTEXT_LENGTH=262144 CHUNKED_PREFILL=8192`, no
  `--enable-multimodal`, no `--enable-metrics`, no `--prefill-decode-interval`) and the benchmark
  (sparkDash, 400 tokens, their prompts). Running this directory with their shape separates the
  two; `../bench/profile_decode.py` shows where a DFlash2 round's ~45 ms go:

```bash
WEIGHTS=nvfp4 STRATEGY=dflash2 MAX_RUNNING=4 CUDA_GRAPH_BS=4 CONTEXT_LENGTH=262144 \
  CHUNKED_PREFILL=8192 MULTIMODAL=0 PREFILL_DECODE_INTERVAL=0 ./serve.sh    # sojufx's server shape
python3 ../bench/perf.py --only decode decode-ru decode-en
WEIGHTS=nvfp4 STRATEGY=dflash2 PROFILE=1 ./serve.sh                        # the profiler on
python3 ../bench/profile_decode.py
```

**sojufx's server shape** (2026-12-24: 4 requests, CUDA graphs to 4, chunks of 8192, no images, no
prefill-decode interval; the run had context 26,214, a typo for 262,144, which a 700-token
answer does not reach): DFlash2 **111.4** code / 41.7 Russian / 56.3 English, the same as this
directory's defaults (114.9 / 42.1 / 55.0). The server shape is not the gap: what is left is the
benchmark (sparkDash, 400 tokens, their prompts) and whatever the profile shows.

**The decode profile** (2026-12-24, NVFP4 + DFlash2, `PROFILE=1` + `../bench/profile_decode.py`):
39 verify rounds in 1,784 ms, so **45.7 ms a round**; the GPU busy 94% (not CPU-bound).

| group | ms a round | share |
|---|---|---|
| dense GEMMs, BF16 | 25.1 | 58% |
| MoE experts (Marlin) | 10.9 | 25% |
| hyper-connection mix | 4.6 | 11% |
| the rest (GDN, QSA, norms, sampling, copies) | ~3 | 6% |

- **The biggest kernel time:** cuBLAS's `cutlass_80_wmma ... bf16 16x16_128x1`, 32 calls a round,
  15.2 ms. That average hid two kinds of call (shown by the second profile, below): 30 a round are
  the GDN input projection at ~215 us, ~235 GB/s already, and **2 a round are the 248,320-row
  `lm_head` at 4.36 ms each** (1 GB in BF16, ~233 GB/s): the target's verify and the DFlash2
  draft's own head, both over the full vocabulary, 8.7 ms of the round. The kernels run inside CUDA
  graphs, so the trace has no shapes.
- **The other BF16 GEMMs** (`_gemv_kernel`, 112 a round, 7.2 ms; smaller cuBLAS tiles, ~2 ms):
  attention and GDN output projections, the drafter.
- **MoE** is ~11 ms a round on Marlin, near the bandwidth (sojufx: ~224 GB/s), little to win.
- **The dense layers already read at the bandwidth;** what can still shrink is the bytes: FP8 /
  MXFP8 weights (half; sojufx's `fast` profile, +10-16% there) and a draft head over fewer rows. The same class
  (`qwen4_exp`) runs Qwen3.8-Flash-Next, where `../patches/gb10_fp8_side.py` (FP8 side layers) gave
  +21% and `gb10_fp8_hc.py` +4%.
- **sojufx's 182 tok/s** comes from the same image and kernels, so the same ~45 ms round: the gap
  is in the benchmark (more drafted tokens accepted on their prompts), not the server.

**`GEMV_FIX` (tried 2026-12-24, off by default).** The first profile read as if cuBLAS ran the GDN
input projection at ~106 GB/s, and SGLang's own SM12x Triton GEMV (`kernels/ops/gemm/sm12x_bf16_gemv.py`,
used by `UnquantizedLinearMethod.apply`, ~236 GB/s) is not used by `bf16_gemm_dispatch`, which the GDN
layers' fused [12352 x 2048] projection calls. `GEMV_FIX=1` (`patches/sglang_sm12x_gemv_dispatch.py`)
adds that branch. Measured with it: DFlash2 110.4 / 42.1 / 58.4, MTP 3/1/4 95.5 / 58.0 / 65.8, the
same as without within the spread; the profile shows why: the projection now takes ~215 us on the
GEMV, as long as on cuBLAS, which was at the bandwidth already (the 475 us average included the two
`lm_head` calls). Kept as a knob, off.

**What a round reads now** (45.7 ms, DFlash2): the two full `lm_head` GEMMs 8.7 ms (2 GB), the other
dense BF16 GEMMs ~16 ms (~3.7 GB: GDN input projections 6.5 ms, output projections and the rest),
MoE 10.8 ms (~2.4 GB), the hyper-connection mix 4.7 ms. All near the bandwidth, so speed now comes
from fewer bytes:
- **a draft head over a short vocabulary** (sojufx / Alssndr0's "hot-token draft head": 49,152 of
  248,320 rows): the draft's 1 GB read becomes ~0.13-0.2 GB, ~3.5-3.8 ms a round (~+8%), lossless (the
  target verifies over the full vocabulary). SGLang's DFLASH has no token map, so this is a patch of
  its DFlash worker;
- **FP8 / MXFP8 for the dense layers and the target head:** ~-1.9 GB, ~-8 ms (~+18% at best), lossy;
  sojufx measured `fast` +10-16% with their eval unchanged;
- **the hyper-connection mix in FP8** (`../patches/gb10_fp8_hc.py`, written for Flash-Next): ~-1.7 ms.

**FP8 weight-only (`FP8_SIDE`, `FP8_HEAD`, `FP8_DFLASH`; 2026-12-24; `auto` by default: on with
NVFP4 and no adapter, each where its strategy allows it; off with fp8 / bf16 weights or an
adapter, not measured there; 0 or 1 forces).** `../patches/gb10_fp8_side.py`, written for Qwen3.8-Flash-Next on the same `qwen4_exp`
class (+21% decode there), converts at load, without a new checkpoint:
- **`FP8_SIDE=1`:** the GDN `in_proj_qkvz` / `in_proj_ba` / `out_proj`, attention qkv / o, the PLE
  key / value projections and the shared expert, in the target and the MTP draft, to FP8 E4M3 with
  a scale per output channel, on SGLang's FP8 Marlin GEMM. It drops GDN's fused BF16 in_proj
  buffer (both halves go through FP8); the boot log lists what was converted and what stayed BF16
  (`FP8 side (target): ...`). Expected: ~3.7 GB a round down to ~1.9, at most ~8 ms of 45.7.
- **`FP8_HEAD=1`** (MTP only): the target's `lm_head` and the MTP draft's slice, after the EAGLE
  worker has built the draft head from the target's. With DFlash2 it is refused: the DFlash worker
  reads `lm_head.weight` as a BF16 matrix (`dflash_worker_v2.py`).
- **`FP8_DFLASH=1`** (DFlash2): the draft's MLPs and o_proj (qkv stays BF16, the worker slices its
  K/V rows). The draft only proposes: acceptance can move, answers cannot.
- **`FP8_SIDE_PREFILL=w8a8`:** prefill-sized inputs of the large layers on FP8 W8A8
  (`../patches/gb10_fp8_prefill.py`, +2-4% prefill on Flash-Next); default every input on Marlin.

Checked against the day-0 source (`b69214f`): `apply_fp8_marlin_linear` / `prepare_fp8_layer_for_marlin`,
`Qwen4ExpForConditionalGeneration.load_weights` (which fuses the GDN in_proj at its end, before the
conversion runs), `Qwen4ExpForCausalLMMTP`, `EagleDraftWorker.init_lm_head`, `DFlashDraftModel.load_weights`.
Not taken over: `../patches/gb10_fp8_hc.py` (the hyper-connection mix), whose kernel module moved
(`layers/hc_mix_triton.py` -> `kernels/ops/gemm/hc_mix.py`). Lossy, so the answers are checked too:

```bash
WEIGHTS=nvfp4 STRATEGY=dflash2 FP8_SIDE=1 FP8_DFLASH=1 ./serve.sh   # boot log: "FP8 side (target)", "FP8 side (DFlash draft)"
python3 ../bench/perf.py --only decode decode-ru decode-en
WEIGHTS=nvfp4 FP8_SIDE=1 FP8_HEAD=1 ./serve.sh                       # MTP 3/1/4; boot log: "FP8 head (target)"
python3 ../bench/perf.py --only decode decode-ru decode-en
(cd ../.. && ./scripts/run-humaneval.sh)                              # thinking off, sandboxed; then the same on
WEIGHTS=nvfp4 ./serve.sh                                              #   the BF16 dense layers for the comparison
```

Measured 2026-12-24 (NVFP4, one stream, thinking off, `perf.py`), against the same servers without FP8:

| | code | Russian prose | English prose |
|---|---|---|---|
| DFlash2 + `FP8_SIDE=1 FP8_DFLASH=1` | **134.2** tok/s (accept 4.5-5.5) | 49.0 (1.6-2.0) | 68.3 (2.0-2.5) |
| DFlash2, BF16 dense | 114.9 | 42.1 | 55.0 |
| MTP 3/1/4 + 32K list + `FP8_SIDE=1 FP8_HEAD=1` | 128.8 (3.2-3.5) | **83.0** (1.9-2.6) | **87.2** (2.1-2.3) |
| MTP 3/1/4 + 32K list, BF16 dense | 93.2 | 61.3 | 63.2 |

- **FP8 gives DFlash2 +17-24%, MTP +35-38%.** MTP gains more: its target head (1 GB a round in
  BF16) is FP8 too, and its draft layer's projections.
- **MTP + FP8 is now the best all-round setting:** 83 tok/s Russian and 87 English (the fastest
  prose on this box), and code within 4% of DFlash2 + FP8.
- **HumanEval, MTP + FP8, thinking off: 93.9% (154/164)**, 8 wrong answers and 2 runtime errors
  (/9, /55, /91, /101, /118, /120, /129, /130, /132, /145), ~200 tokens a problem, 127 s at 4
  streams (260 tok/s aggregate). That is the 27B's level with thinking off (93.9% Docker, 95.1%
  native, `results/RESULTS.md`). The same run without FP8 is still to do, to show what FP8
  itself costs (expected: within a problem or two).
- **HumanEval, MTP + FP8, thinking on (`think`, the template's xhigh): 97.6% (160/164)**, 98.2%
  without the one cut at 16,384 tokens (/145); wrong: /32, /91, /103. ~515 tokens a problem,
  404 s at 4 streams. The 27B on the same `think`: 97.0% (159/164) at ~945 tokens a problem,
  19 min. These two are the reason the defaults moved to NVFP4 + FP8 + MTP.

**`FP8_SIDE_PREFILL=w8a8`** (prefill-sized inputs of the 82 large FP8 layers on FP8 tensor
cores instead of Marlin; 2026-12-24, after a fix: its self-check had built bfloat16 scales
under SGLang's bfloat16 default and stayed off): 100K-token prefill 26.7 s against 27.2-27.4
on Marlin, 253K in 76.7 s against 79.5, needle 8/8: **+2-3%**, as on Flash-Next. The dense
layers are not where Qwen4's prefill goes; it stays off by default (activations to FP8 for
that small a gain).

**Where a prefill goes** (`PROFILE=1`, `profile_decode.py --prefill 32768`, 2026-12-24; the
defaults: NVFP4, FP8 hooks on Marlin, FP8 KV; three 8192-token chunks, ~6 s under the
profiler, GPU busy 99%; two runs within 1%):

| group | share | what |
|---|---:|---|
| MoE experts | 24% | Marlin MoE (NVFP4 weights, BF16 math: no FP4 tensor cores) + the sum over experts |
| dense GEMM, Marlin | 19% | the FP8 hooks' layers: Marlin is a weight-only kernel for few rows |
| norm / elementwise | 19% | RMS norms and gates over the 4 hyper-connection streams ([8192, 4, 2048]) |
| other | 14% | QSA's sparse attention (`_sparse_gqa_chunk_prefill` / `_prefill`, Triton); grows with the context |
| hyper-connections | 8% | `hc_combine_kernel` |
| dense GEMM, BF16 | 7% | cuBLAS (layers the hooks leave in BF16) |
| GDN | 5% | conv1d, the split, FlashInfer's delta rule |

No single lever: the two GEMM groups (43%) are where FP4-Local's vLLM / b12x stack differs
(FP4 tensor cores for experts on prefill, MXFP8 GEMMs), the elementwise fifth is the width of
the hyper-connection streams. sojufx tried a 16K chunk (8K prefill 7% slower, 32K no faster),
Triton GDN prefill (9-10% slower) and FlashInfer's CUTLASS MoE runner (no decode gain; prefill
not reported); the CuTe-DSL MoE runner does not start on GB10.

Then each lever on its own (`perf.py --only prefill`, 2026-12-24, MTP + FP8 KV throughout):

| prefill, tok/s | 8K | 32K | 100K | decode, code / ru / en |
|---|---:|---:|---:|---|
| defaults (FP8 hooks on Marlin, Marlin MoE) | 3,520 | 4,036 | 3,666 | 125.2 / 84.1 / 87.5 |
| `FP8_SIDE=0 FP8_HEAD=0` (cuBLAS BF16) | 3,653 | 4,037 | 3,715 | (93.2 / 61.3 / 63.2 before) |
| `FP8_SIDE_PREFILL=w8a8` | 3,860 | 4,171 | 3,798 | the same (decode stays on Marlin) |
| `MOE_BACKEND=flashinfer_cutlass` | **4,286** | **4,499** | **4,074** | 120.1 / 82.5 / 87.2 |

- The FP8 hooks cost prefill nothing that matters (Marlin within 0-4% of cuBLAS BF16).
- W8A8 for the dense layers: +3-10%.
- **FlashInfer's CUTLASS MoE runner: +11-22% prefill**, the experts on the FP4 tensor cores
  (W4A4, as RadixArk calibrated them; Marlin keeps activations BF16), for -4% code decode and
  prose level.
- **Both (`MOE_BACKEND=flashinfer_cutlass FP8_SIDE_PREFILL=w8a8`): 4,527 / 4,645 / 4,207 tok/s
  (+29% / +15% / +15%)**, decode level (two runs: 124.5 / 79.9 / 89.6, 121.6 / 83.5 / 86.3),
  HumanEval thinking on 96.3% (158/164; 97.5% without the 2 cut at 16,384: /145, /163) against
  97.6% (160/164) on Marlin: two problems, one of them one more cut, inside one run's noise.
  **The default since** for NVFP4 without an adapter (`MOE_BACKEND=auto`, `FP8_SIDE_PREFILL=w8a8`);
  `MOE_BACKEND= FP8_SIDE_PREFILL=marlin` for the Marlin shape.

The native profile has the same knob as an import hook (`../patches/gb10_qwen4.py`, `GEMV_FIX` in
`../models/qwen4-35b.sh`), off as well; and the same `FP8_*` knobs.

The same model on stock SGLang 1.0.1, without Docker: `../models/qwen4-35b.sh`.

## FP8 KV cache, a 262K window, thinking budgets

Measured 2026-12-24 on the defaults (NVFP4 + FP8 hooks + MTP) with `KV_DTYPE=fp8_e4m3
CONTEXT_LENGTH=262144`:
- **`needle.py --seed 1`: 8/8 facts recalled** at 252,806 prompt tokens, 5% to 95% depth,
  thinking off; 89.7 s end to end (prefill ~3,150 tok/s).
- **`longctx.py --ctx 250000 --streams 1 2 --gen 1000`:** one stream TTFT 80.2 s; two resident
  at once (peak KV 40%); **the pool holds ~1.27M tokens, ~5 streams of 254K** at mem 0.65. Prefill
  is one sequence at a time, so the second stream waits for the first (TTFT 161 s).
- **`think_budget.py`: every budget kept, with MTP drafting:** 128 -> 129 reasoning tokens, 0 -> 1,
  2048 / 512 above the model's own length (100-350 here). An answer came after every cut; 14 of
  15 right (budget 0, the train problem: 15:35 instead of 14:35). The model moves its working
  into the answer once cut (answer tokens 326 -> 353 at 0, 379 -> 464 at 128), so a budget
  trims the reasoning block more than the total.
- **Decode with FP8 KV (`perf.py`): 125.2 code / 84.1 Russian / 87.5 English**, level with BF16
  KV (128.8 / 83.0 / 87.2). So FP8 KV and the 262K window are the defaults since
  (`KV_DTYPE=bf16 CONTEXT_LENGTH=` for the old ones).

The commands:

```bash
KV_DTYPE=fp8_e4m3 CONTEXT_LENGTH=262144 ./serve.sh   # boot log: max_total_num_tokens = the KV pool
python3 ../bench/needle.py --seed 1                  # ~250K tokens, 8 facts at 5-95% depth
python3 ../bench/longctx.py --ctx 250000 --streams 1 2 --gen 1000   # prefill time, two resident
python3 ../bench/think_budget.py                     # budgets none / 2048 / 512 / 128 / 0
```

- Then `./serve.sh` (BF16 KV) and `needle.py --seed 1` again: the same prompt, so a fact lost
  with FP8 KV and kept with BF16 is the cache's rounding.
- The KV here is small already (10 QSA layers, ~20 KB a token in BF16, ~5 GB for 262K), so FP8
  KV buys room for more long streams at once, not a longer single one.
- A thinking budget is `"custom_params": {"thinking_budget": N}` per request, kept only with
  `--enable-strict-thinking` (`STRICT_THINKING=1`, the default); SGLang applies it in the
  grammar's token filter, so whether it holds with MTP drafting is what `think_budget.py` shows.

## Unknowns

- BF16 weights; HumanEval without FP8 (with FP8 + MTP: 93.9%, above).
- LoRA with the DFlash2 draft (MTP works, above).
- Whether a DFlash2 draft trained on Russian answers (SpecForge, from Qwen4's
  own outputs) closes the prose gap: RadixArk's accepts 1.6 on Russian, 5.1
  on code.
- MTP speed with the BF16 KV cache (the default since; the MTP rows above ran
  the image's FP4 KV), and `KV_DTYPE=fp8_e4m3`.
- `image.lock` pins a moving tag's build of 2026-12-04; to move on purpose:
  `rm image.lock && EXPECT_PREFIX= ./pull.sh`.
