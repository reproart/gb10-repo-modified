# Inkling-2-Mini on Diffbot's SGLang recipe

[`diffbot/Inkling-2-Mini-DFlash2-DGX-Spark`](https://huggingface.co/diffbot/Inkling-2-Mini-DFlash2-DGX-Spark)
(Apache-2.0, release 1.1) serves `thinkingmachines/Inkling-2-Mini` on one DGX Spark. It uses the
LMSYS SGLang image that [`../sglang-inkling`](../sglang-inkling/README.md) runs (the same digest,
`efac853b`). Their kernel patches are mounted into it, about 800 files across eight build folders.
The drafter is their t5a: a 5-layer DFlash2, fine-tuned from incoai's line for agentic coding and
long code. It runs from a pre-quantized mix (int8 attention, 4-bit FFN).

This directory fetches the recipe at a pinned revision and starts it the way the other servers
here start:
- port 8888, every address, no key;
- memory prepared before the start;
- in the foreground.

It also adds `../sglang-inkling`'s thinking switch. Nothing of Diffbot's is copied into this
repository.

```bash
./fetch.sh                       # their repository (~1.6 GB), base weights at 1fb4134b (hard links: no extra disk)
./serve.sh                       # PROFILE=agentic: 262K context, MEM 0.82; the first start compiles 15-25 min
PROFILE=long ./serve.sh          # 1M context and image input
python3 ../bench/perf.py         # the same benches as for ../sglang-inkling
./test-lane.sh                   # serve.sh and fetch.sh against stand-ins (25 checks)
```

Stop the other model server first (one pool of memory); `serve.sh` refuses otherwise. The model
id is `inkling-2-mini`, as in `../sglang-inkling`, so clients and `../bench` don't change.

## What is pinned

| | Repository | Revision |
|---|---|---|
| Recipe, t5a drafter, mix | `diffbot/Inkling-2-Mini-DFlash2-DGX-Spark` | `ce70087a73d806c46540952d7a3d768a685027d5` (1.1) |
| Base weights | `thinkingmachines/Inkling-2-Mini` | `1fb4134b9a74f9681054f4ef82e4bf1f458a2337` (their check) |
| Image | `lmsysorg/sglang@sha256:efac853b…` | pinned in their profiles; `../sglang-inkling/image.lock` |

**The base folder.** Their `serve.sh` checks every file the server reads against
`recipe/base-1fb4134b.sha256`. `../sglang-inkling` serves `ed40e7da`, the next commit, which only
adds `"dtype": "bfloat16"` to `config.json`: the weights are the same bytes (`65e60f51…`).
`./fetch.sh base` builds `BASE_DIR` (`/models/thinkingmachines/Inkling-2-Mini-1fb4134b`):
- hard links to the files of `OUR_BASE_DIR`;
- 1fb4134b's own `config.json`;
- then their list is checked.

Neither folder is written in place (both are mounted read-only), so they stay the same bytes, and
deleting one keeps the other. Without `OUR_BASE_DIR`, or on another filesystem, it downloads 1fb4134b
(~20 GB).

## How it starts

Their `recipe/serve.sh` does the following:
- checks the checkout (`SHA256SUMS`), the base weights (once per folder, a marker in `CACHE_DIR`)
  and the drafter / mix pins;
- fills the profile's row (`recipe/profiles/<PROFILE>.row`: every switch of their stack, as they
  benchmarked it);
- hands the row to their stack's launcher, which runs `docker run`.

Here it runs with a stand-in for `docker` on PATH that records that command; their own DRY_RUN
test does the same. `serve.sh` then changes four things in that command and runs it:

| | Theirs | Here |
|---|---|---|
| Address | `127.0.0.1:PORT`; any other refused without `API_KEY` | `HOST:8888` (0.0.0.0), no key unless `API_KEY` |
| Thinking switch | none: `enable_thinking=false` does nothing, a request naming no effort gets 0.9 | `PATCH_THINKING=1`: `../sglang-inkling/patches/sglang_inkling_thinking.py`, run in the container after their DFlash2 script, before the server |
| Default effort | 0.9 | `REASONING_EFFORT` (medium = 0.7), as `../sglang-inkling` |
| Further flags | none | `EXTRA_ARGS`, after theirs |

None of their files touches `serving_inkling.py`, the file the thinking patch edits. If their
container script changes shape, `serve.sh` refuses instead of guessing (`PATCH_THINKING=0` starts
it without the patch).

## Settings

All in `config.sh`; each can be set from the shell.

| Setting | Default | What it does |
|---|---|---|
| `PORT`, `HOST` | 8888, 0.0.0.0 | where it listens; 127.0.0.1 = this machine only |
| `API_KEY` | empty | empty = no key; set one when the port is reachable from a network you don't trust |
| `PROFILE` | `agentic` | `agentic` (262,144 tokens, what they measured) or `long` (1,048,576 tokens, image input) |
| `MEM` | the profile's, 0.82 | SGLang's `--mem-fraction-static`; 0.82 leaves the host ~20 GB (their runs: 7-10 GB available at the lowest). `../sglang-inkling` runs 0.45 |
| `REASONING_EFFORT` | `medium` | the effort of a request naming none: none, minimal, low, medium, high, xhigh, max or a number; empty = 0.9 |
| `PATCH_THINKING` | 1 | `enable_thinking=false` means "none" (the patch above) |
| `EXTRA_ARGS` | empty | more `sglang.launch_server` flags, e.g. `--prefill-decode-interval 1` (unmeasured with their stack) |
| `CHECK_BASE` | 1 | 0 = their check of the base weights skipped, for other weights in `BASE_DIR` (OpenUncensored's merge: not measured by them) |
| `BASE_DIR`, `OUR_BASE_DIR` | `…/Inkling-2-Mini-1fb4134b`, `…/Inkling-2-Mini` | the base folder, and the one it is linked from |
| `CACHE_DIR` | `~/.cache/inkling2-mini-t5a` | compiled kernels and the server's logs, kept between starts (theirs) |
| `MEM_PREP`, `MIN_FREE_GIB`, `DETACH` | 1, MEM x memory + 4, 0 | as the other servers here |

`DRY_RUN=1 ./serve.sh` prints the command with a key masked and starts nothing. It still runs
their checks: checksums, the base weights the first time.

## Measured here

2026-12-28, one Spark, `PROFILE=agentic`, MEM 0.82, `PATCH_THINKING=1`, `../bench/perf.py` as for
`../sglang-inkling` (thinking off = effort `none`). The right column is `../sglang-inkling`'s
DFlash2 rows from its README (2026-11-28: another session, not an A/B in one boot):

| | Diffbot's recipe | `../sglang-inkling` | |
|---|---:|---:|---:|
| Decode, code, 700 tokens | **98.7** tok/s (accept 5.1-5.7) | 74.5 | +32% |
| Decode, Russian prose | **61.2** (accept ~2.0; 60% Cyrillic, see below) | 39.2 | +56% |
| Decode, English prose | 67.5 (accept ~2.35) | | |
| Prefill 2K / 8K / 32K / 101K | **4,045 / 5,766 / 5,981 / 4,960** | 2,748 / 3,503 / 3,347 / 2,771 | +47 / +65 / +79 / +79% |
| Aggregate at 32 / 48 streams | 597 / 741 | 565 / ~672 | +6 / +10% |
| Longest pause of a stream during a 32K prefill, 1 / 4 streams | 3.60 / 3.62 s | 9.77 as is, 2.69 with `--prefill-decode-interval 1` | |
| TTFT, short prompt | 157 ms | | |

- **Their prefill figure holds:** 5,981 tok/s at 32K, against 5,827 at 35K on their card.
- **72 streams queue:** their cap is 48 running requests.
- **Host memory with the server up:** 7.5 GiB free, 13.6 GiB available.
- **The Russian row** flags an answer at 60% Cyrillic letters. At `none` Inkling still opens with a
  little reasoning, often in English, so the row is partly English text (as it may be in the
  other lane).
- **The long-context rows** flag "the answer looks wrong" ("The user pasted a long..."). That is
  the same artifact `../vllm-inkling` describes: perf.py allows 8 tokens, and at `none` the model
  opens with reasoning, so its answer is only the start of it.

## Their numbers (their model card, not measured here)

One DGX Spark, greedy, the model's default effort (0.9), MEM 0.82 against 0.55 for the stock
engines:

| | Stock SGLang | Their recipe | `../sglang-inkling` (DFlash2, ours, MEM 0.45) |
|---|---:|---:|---:|
| Prefill ~35K, tok/s | 3,205 | **5,827** | 3,347 (32K) |
| Decode, 1 stream, 2K context | 54.4 | **101.0** | 74.5 (code, 700 tokens) |
| Decode, 1 stream, 32K context | 53.4 | 70.9 | |
| Decode, 4 streams at 16K, aggregate | 109.4 | 164.3 | |
| Agentic replay, 96 requests, 1 user | 952.5 s | 521.5 s | |

Their quality check is the KL divergence to the reference: 0.00639 nats, against 0.00626 for stock
SGLang. Not known for here:
- **Russian prose.** t5a was fine-tuned on code; on prose, ours (incoai's DFlash2) gives 39.2 tok/s.
- **Pauses of other streams during a long prefill.** Their prefill chunk is 12,288 tokens, with no
  `--prefill-decode-interval`. `../sglang-inkling` cut the longest pause from 9.8 to 2.7 s.
- **Memory beside other programs.** Nothing large fits beside 0.82.

Measure with `python3 ../bench/perf.py`, as for `../sglang-inkling`.
