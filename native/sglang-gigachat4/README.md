# GigaChat 4 37B-A4B on SGLang (LMSYS nightly container)

`ai-sage/GigaChat4-37B-A4B` is Sber's hybrid MoE: 37B parameters, 4B active
(32 layers, 192 routed experts with 8 a token plus a shared one), 24 Gated
DeltaNet layers and 8 MLA layers with DeepSeek Sparse Attention (DSA, 2048
tokens a query), a 1M context, instant and reasoning modes in one checkpoint.
The instruct release is blockwise FP8 (~41 GB) with an MTP layer and a
5-layer DFlash2 draft (`dflash_draft/`) in the same repository; BF16, base and
GGUF repositories exist too. Russian and English. **Noncommercial License
1.0**: personal, research and testing use only.

Why it is here: Russian. Its tokenizer spends 63 tokens on a Russian
paragraph that takes Qwen3.8 72 and MiniCPM5 93 (English: 64 / 62 / 62), and
its drafts were trained by the same team, so Russian prose may not lose the
draft acceptance that Qwen3.8-27B's DFlash2 loses (2.3 tokens a step on
Russian prose against ~10 on code, `../README.md`).

SGLang has the model in main since 2026-11-26 (sgl-project/sglang#50613), not
in a release (1.0.0 of 2026-12-01 carries GigaChat 3.5 only), and its nightly
wheels are x86_64 only. LMSYS's nightly images are multi-arch, so this
directory runs `lmsysorg/sglang:nightly-dev-cu13-20261203-daba845f` (SGLang
daba845f, 2026-12-02), pinned by digest in `image.lock`, as
`../sglang-inkling/` runs its model's image.

```bash
../scripts/mem-prep.sh idle && hf download ai-sage/GigaChat4-37B-A4B \
  --revision 1b4ca599016ae8171b67e288811146219c93eea7 \
  --local-dir /models/ai-sage/GigaChat4-37B-A4B
./pull.sh                     # the container (~16 GB compressed), the digest in image.lock
./serve.sh                    # MTP, the card's recipe; http://<host>:8888/v1, "gigachat4-37b"
STRATEGY=dflash2 ./serve.sh   # the bundled DFlash2 draft (block 8, the cookbook's flags)
STRATEGY=off ./serve.sh       # no draft
python3 ../bench/perf.py --only decode decode-ru decode-en
python3 ../bench/perf.py --only decode-ru decode-en --thinking
```

One server at a time: `serve.sh` refuses next to the SGLang service or any
other model container, and they refuse next to it.

## What this directory adds to the card's recipe

| | |
|---|---|
| **DSA on GB10** (`patches/sglang_gigachat4_dsa_sm12.py`, `DSA_SM12=1`) | SGLang picks DSA kernels by GPU generation, and for SM12x its defaults are SM90 / SM100 kernels (trtllm, flashmla_sparse). Its one sparse MLA kernel for SM120/SM121, FlashInfer's `flashinfer_sparse_mla`, is gated to GLM's DSA models with an FP8 KV cache, in two places (the default in `arg_groups/overrides.py`, the check in `kernels/ops/attention/flash_mla_sm120.py`). GigaChat 4's MLA is DeepSeek's geometry (kv_lora_rank 512, rope 64, nope 128), the layout that kernel was written for, so the patch adds GigaChat 4 and its MTP layer to both gates; `KV_DTYPE=fp8_e4m3` goes with it. GLM keeps its path, nothing else changes. `DSA_SM12=0` leaves SGLang as shipped, with `DSA_PREFILL` / `DSA_DECODE` for its other backends (`tilelang` for both is the generic FP8 one). |
| **Thinking switch** (`patches/sglang_gigachat4_thinking.py`, `PATCH_THINKING=1`) | The template and SGLang's `gigachat4` reasoning parser read `chat_template_kwargs.reasoning` (default on) and nothing else, so `enable_thinking=false` (what chat clients and `../bench/` send) left reasoning on. The patch sets `reasoning` from `enable_thinking` / `thinking` in `ChatCompletionRequest`'s own validator when a request does not name it, so the template and the parser agree. |
| `--enable-metrics`, `--served-model-name`, `--prefill-decode-interval 1` | as in the other directories (`bench/` reads the metrics; streams keep decoding during a long prefill) |

Both patches are applied inside the container at each start (it is `--rm`) and
refuse a file they were not written for. `python3 test_patches_cpu.py` checks
them on verbatim excerpts of SGLang daba845f (`testdata/`): GigaChat 4 passes
both SM12 gates, GLM still does, other models, BF16 KV and other GPU
generations still do not; the validator sets `reasoning` and a request's own
value wins. Both were also applied once to the full daba845f sources.

## Unknowns, in the order a first boot meets them

1. **The image on GB10.** A CUDA 13 multi-arch nightly; not run on a Spark here
   before.
2. **The SM12 sparse MLA kernel with GigaChat 4.** Validated by SGLang for GLM
   only. The boot log names the DSA backends ("Set DSA backends ..."); if the
   kernel refuses the geometry or answers garbage, `DSA_SM12=0
   DSA_PREFILL=tilelang DSA_DECODE=tilelang ./serve.sh` is the next try.
3. **The DSA indexer** (FP8 MQA logits; DeepGEMM on CUDA). GLM's SM12 path
   runs it, so it is expected to work.
4. **The drafts.** MTP's dense MLA layer and DFlash2's MLA draft
   (`DRAFT_ATTENTION_BACKEND=flashinfer`, the cookbook's) on SM121.
5. **Memory.** `MEM_FRACTION=0.75` (41 GB of weights); the 27B runs 0.80-0.85.

## Measured

2026-12-03, `../bench/perf.py --only decode decode-ru decode-en` (single stream,
temperature 0, thinking off, 700 tokens), one boot each, defaults otherwise
(`DSA_SM12=1`, FP8 KV, `max_running_requests` 48 as SGLang chose):

| | MTP (3 steps, 4 verified; default) | DFlash2 (block 8) |
|---|---:|---:|
| Code | **58.7 tok/s**, 2.9-3.3 a step | 28.4, 4.75-5.6 a step |
| Russian prose | **43.3**, 2.1-2.4 a step | 14.6, 2.4-2.7 a step |
| English prose | **40.8**, 2.2-2.4 a step | 12.3, 2.3 a step |

- The SM12 sparse MLA path serves the model: the answers are coherent, the
  Russian ones in Russian (`perf.py` checks both).
- Russian costs the draft nothing against English (MTP 2.1-2.4 tokens a step on
  both), unlike Qwen3.8-27B's DFlash2 (2.3 against 2.8); prose against code
  is the drop, as everywhere. In text: 63 GigaChat tokens hold what takes
  Qwen3.8 72, so 43.3 tok/s is ~49.5 Qwen-token/s of Russian, level with
  Flash-Next (~50) and twice Qwen3.8-27B (22).
- DFlash2 accepts more (5 a step on code) but a step takes ~175-180 ms against
  MTP's ~52: something on its path is slow on GB10 (the draft's own weights,
  ~1 GB in BF16, are a few ms). Not diagnosed yet; MTP is the default.
