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

## HumanEval

2026-12-03, `../../scripts/run-humaneval.sh` (164 problems, 4 streams), stock
model (no ABLATE / STEER), MTP:

| | pass@1 | tokens |
|---|---:|---:|
| reasoning off (`enable_thinking=false` -> `reasoning=false`) | 87.8% (144/164, 20 wrong answers) | ~107 a problem |
| reasoning on (`think-medium`) | 97.0% (159/164; 97.5% without the one truncated at 16,384) | ~900 a problem |
| reasoning on (`think`) | **98.8%** (162/164: /116, /145 wrong) | ~890 a problem; 1,297 s at 4 streams |

As the card has it: the instant mode is much weaker (its LiveCodeBench 52
against 85 with reasoning, GPQA 55 against 70); with reasoning it is level
with Qwen3.8-27B FP8 (97.6% without) and Ling-3.2-air (98.2% with). For code,
leave reasoning on (the template's default). The shortest instant-mode failures
are wrong code, not extraction misses: HumanEval/54 compares character counts
(`Counter`) where sets are asked, /120 takes the last k elements instead of
the largest and sorts them descending, /101 splits on `[,\s]+`, which leaves an
empty word after a trailing comma and for an empty string.

## Draft vocabulary (`DRAFT_VOCAB`, MTP)

Each MTP draft step scores the whole head, 128K rows x 2560 in BF16 (~0.65 GB, ~3
ms of a ~52 ms round at 3 steps); `--speculative-token-map` makes the draft
score only a list of ids, the head's rows cut to it once at load. The target
verifies against the full vocabulary, so answers do not change; a token outside
the list cannot be drafted, a rejection where the target wants it.
`../bench/draft_vocab.py` builds the list from this model's own answers, with
the server up: built-in Russian / English prose and code prompts (plus
`--prompts` files), thinking off and on, three answers each at temperature 0.7;
it keeps every special token and the lowest 512 ids, ranks the rest by count,
fills up by BPE order, and reports the coverage on held-out prompts.

```bash
./serve.sh                                     # once, to build it
python3 ../bench/draft_vocab.py --tokenizer /models/ai-sage/GigaChat4-37B-A4B/tokenizer.json \
  --out draft-vocab-{n}.json --n 16384 32768 65536
./serve.sh                                     # DRAFT_VOCAB=auto: draft-vocab-32768.json here if it exists
DRAFT_VOCAB=draft-vocab-16384.json ./serve.sh
```

`serve.sh` turns the JSON into the `torch.save`d list SGLang reads, inside the
container at start.

Measured 2026-12-03 (MTP 3/4, one boot): `draft_vocab.py` with the defaults
counted 112K tokens (14.6K distinct) in 10 min; holdout coverage 89.9% / 94.1% /
97.3% at 16K / 32K / 64K ids. With the 32K list: **64.1 / 46.7 / 43.3** tok/s
code / Russian / English prose against 58.7 / 43.3 / 40.8 (+9% / +8% / +6%), the
draft accepting about as much (3.2 a step on code, 2.0-2.1 on prose): the gain
is the cheaper draft step. The coverage is low for a 32K list because the
defaults count few tokens and fill the rest by BPE order; more `--rounds` or
your own `--prompts` raise it.

## Abliteration and control vectors (`ABLATE`, `STEER`)

`patches/gb10_gigachat4_edit.py`, hooked into SGLang's `GigaChat4ForCausalLM` by
`patches/sglang_gigachat4_edit_hook.py` when either is set. The weights stay as
they are; the hooks act on what the FP8 model computes, for every request of
the server. The MTP / DFlash2 draft is not edited (its acceptance may drop).

```bash
ABLATE=1 ./serve.sh                          # kabachuha's Lucid edit (download: config.sh)
STEER=optimism:1.5 ./serve.sh                # a pole of kabachuha's control vectors, + its debias at 1.0
ABLATE=1 STEER=simple:1.0 ./serve.sh         # both
STEER=/path/a.gguf:1.0,/path/b.gguf:0.5 ./serve.sh
```

- **ABLATE**: a [Lucid](https://github.com/fakerybakery/lucid) edit file
  (`.npz`: a direction per layer, strengths for attention / shared expert /
  routed experts, the post-norm gains). Lucid's edit is `W' = W - s P P^T W` on
  each writer, `P = orth(g * Q)` with the sandwich norm's gain `g`; the hooks
  do the same to the writer's output, `y' = y - s P (P^T y)`: the attention
  output before its post-norm, the shared expert's output, and the routed
  experts' sum (SGLang adds the routed sum into the shared expert's tensor, so
  the hook takes the shared part off before projecting the routed one).
  Projecting the computed output leaves no residue from the FP8 rounding, which
  a LoRA computed on BF16 weights would (the 27B's `LORA=ablit` did). The log
  prints Lucid's fingerprint; kabachuha's edit is `60f8aabf82092cf7` (its card:
  refusals 267 -> 10 of 300, KL 0.11; strengths 0.81-6.88 on attention,
  0.55-0.92 shared, 3.41-3.70 routed, layers 8-31). `ABLATE_ALPHA` scales them.
- **STEER**: llama.cpp control vectors (`direction.<layer>`), added to the
  residual stream after their layer as `--control-vector-scaled` does: to the
  stream's written residual, before the next boundary adds the layer's
  post-normed contribution, so the vector enters once and unnormalised.
  [kabachuha's set](https://huggingface.co/kabachuha/GigaChat4-37B-A4B-control-vectors)
  (CC-BY-4.0, layers 1-30): optimism / nihilism, compassion / sadism, empathy /
  sociopathy, honesty / machiavellianism, humility / narcissism, simple /
  ornate language; each pole goes with its axis' debias vector at 1.0, which
  `STEER=<pole>:<scale>` adds by itself.

`python3 test_edit_cpu.py` (torch on CPU) checks the hooks against the edited
weights themselves on a stand-in layer with SGLang's order of work (equal to
1e-6), the steering against the stream arithmetic, the loaders (Lucid's basis
reproduced to 7e-9 on kabachuha's file, its fingerprint matching the card), and
that only the target class gets hooks.

Measured 2026-12-03 (MTP 3/4, `../bench/perf.py --only decode decode-ru
decode-en`, one boot): `ABLATE=1` 48.4 / 39.5 / 36.6 tok/s code / Russian /
English prose against 58.7 / 43.3 / 40.8 without (-17% / -9% / -10%); the draft,
not edited, accepts ~6% fewer tokens (code 2.9 a step against 3.1, prose
2.0-2.1 against 2.2), the rest is the hooks (72, a few small kernels each, on the
verify pass). It runs and answers; `ABLATE=1 STEER=simple:1.0` runs too, and the
style visibly changes.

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

MTP depth (2026-12-03, same bench, one boot each):

| `MTP_STEPS` / `MTP_DRAFT_TOKENS` | 2 / 3 | **3 / 4** (default) | 5 / 6 |
|---|---:|---:|---:|
| Code | 55.9 (2.6-2.7 a step) | **58.7** (2.9-3.3) | 52.0 (3.6-4.3) |
| Russian prose | **44.8** (2.1-2.2) | 43.3 (2.1-2.4) | 33.3 (2.2-2.4) |
| English prose | **43.2** (1.8-2.1) | 40.8 (2.2-2.4) | 30.9 (2.0-2.4) |
| A step | ~47 ms | ~52 ms | ~70-77 ms |

A deeper draft buys code a little acceptance and prose none, and each draft
step costs ~5-12 ms: among it the head, 128K x 2560 BF16 (~0.65 GB) read again
per step. 2 / 3 is 3-6% faster on prose and 5% slower on code; the default
stays the card's 3 / 4. A draft-vocabulary shortlist (as `../vllm-flash-ar/`'s
DRAFT_VOCAB) would cut the head's share.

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
  On the same box Qwen4-35B-A3B's DFlash2 (`../sglang-qwen4/`, same eager
  draft worker, a GQA draft) takes ~50 ms a step at ~5 accepted (96 tok/s on
  code). So the cost is specific to this lane, not to DFlash on GB10 in
  general. The suspects:
  - the MLA draft's attention under flashinfer on SM121
    (`DRAFT_ATTENTION_BACKEND`);
  - the target verifying 8 tokens through the DSA layers on their SM12 path
    (MTP verifies 4).

  To find out:
  1. `DRAFT_ATTENTION_BACKEND=triton STRATEGY=dflash2 ./serve.sh`;
  2. `DFLASH_BLOCK=4`, to see whether the step cost changes;
  3. `PROFILE=1 STRATEGY=dflash2 ./serve.sh`, then
     `python3 ../bench/profile_decode.py`: GPU time per kernel group against
     idle time.
