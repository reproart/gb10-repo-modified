# Muse Glimmer 1.5 30B on Diffbot's stack (vLLM, Docker)

[`diffbot/Muse-Glimmer-1.5-30B`](https://huggingface.co/diffbot/Muse-Glimmer-1.5-30B)
(Apache-2.0, 2026-12-24) is a serving stack, not new weights. It is built for coding agents:
long prompts, short replies.

- **Weights:** Meta's BF16 checkpoint, quantized to FP8 by vLLM at load, with Meta's NVFP4 codes
  placed beside it.
- **Kernels:** ~45 plugin files and CUDA kernels mounted into the official vLLM image (another
  digest than `../vllm-muse-glimmer`'s). Prompts run with W4A4 feed-forward layers, FP8 attention
  projections and 4-bit attention on the 13 global layers.
- **Drafting:** Diffbot's drafter (Meta's, fine-tuned for agentic coding, block 24), with a
  4-bit head and draft trees.

This directory fetches their repository at a pinned revision. Their own
`recipe/dgx-spark/serve.sh` builds the docker command (under its `DRY_RUN`); `serve.sh` here
starts that command the way the servers here start, so clients and `../bench` see no difference
from `../vllm-muse-glimmer`:
- port 8888 on every address, model name `muse-glimmer`;
- no API key unless `API_KEY` is set (their script always adds `--api-key`; ours drops it);
- memory prepared, in the foreground.

Which of the two Muse servers to run when: the handbook (Russian),
[`../docs/muse-glimmer.md`](../docs/muse-glimmer.md) §3a. In short: one to four sessions with
long prompts, this one; more streams, several adapters or runtime adapter loading,
`../vllm-muse-glimmer`.

Nothing of Diffbot's is copied into this repository.

```bash
./fetch.sh                       # Diffbot's drafter + Spark stack (~2 GB), Meta's BF16 (~55 GB) and NVFP4 (17.4 GB)
./serve.sh                       # the first start compiles kernels: 5-7 minutes
python3 ../bench/perf.py         # the same benches as for ../vllm-muse-glimmer
./fetch.sh lora; LORAS=uncensored ./serve.sh   # optional: grumd0's adapter as model "muse-glimmer-uncensored"
./test-lane.sh                   # serve.sh against stand-ins (26 checks)
```

## Pins

| | Repository | Revision |
|---|---|---|
| Stack and drafter | `diffbot/Muse-Glimmer-1.5-30B` (`drafter/`, `recipe/dgx-spark/`) | `2be9041faac66e0b8eb0768fc2af0ea63382e639` |
| BF16 checkpoint | `meta-models/Muse-Glimmer-1.5-30B` | `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` |
| NVFP4 checkpoint | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` | `10be8b0abc62ea899ac715f7d9ad29517b203604` |
| Image | `vllm/vllm-openai@sha256:fe4b7680937b391c393e30c72324cb7cf16e1c2e8955d1989d52c5aee1aaa92f` | pinned in their `serve.sh`, pulled on the first start (~36 GB) |

The checkpoints go under `MODELS_DIR` (`/models/meta-models`), each in a folder of its own name,
as their script wants. The NVFP4 one is the folder `../vllm-muse-glimmer` already serves.

## Settings

All in `config.sh`; each can be set from the shell.

| Setting | Default | What it does |
|---|---|---|
| `PORT` | 8888 | the port |
| `HOST` | 0.0.0.0 | the address it listens on (their `BIND`); 127.0.0.1 = this machine only |
| `API_KEY` | empty | empty = no key, as on the other servers; set one when the port is reachable from a network you don't trust |
| `SERVED` | `muse-glimmer` | the model name clients send |
| `UTIL` | 0.70 | share of the memory (theirs). The K/V pool holds ~2.3M tokens: two 1M requests at once, or four adding up to ~2.3M. Four full 1M contexts need ~0.90 (not tried) |
| `MAX_LEN` | 1048576 | longest prompt + reply |
| `MAX_SEQS` | 16 | requests at once; their draft trees cover the first 4 |
| `DRAFTER` | `diffbot` | `diffbot` (theirs, 23 drafts, draft trees), `meta` (Meta's, 15 drafts; `./fetch.sh draft`) or a folder |
| `NUM_SPEC` | 23 / 15 | drafts a step, by `DRAFTER`; their verify kernels take 23 or 15 |
| `TEMPLATE_DATE` | 0 | 0: without the template's "Current date: <today>." (it opens every prompt, so at midnight the prefix cache of every conversation is lost); a client wanting the date sends `chat_template_kwargs.current_date` or puts it in its system prompt. 1: the template's date from the server's clock |
| `LORAS` | empty | adapters through vLLM's LoRA (below; ~22% slower prompts for every request while set): `uncensored` (grumd0's, model `muse-glimmer-uncensored`; `./fetch.sh lora`), `hooks` (ours, model `hooks`), both comma-separated, or `name=dir,...` of PEFT adapters; copied under `CACHE_DIR/loras/` |
| `UNCENSORED_DIR`, `HOOKS_DIR` | `/models/grumd0/…-OpenUncensored-LoRA`, `~/.cache/gb10-train/runs/hooks/adapter` | the folders of the short names |
| `NAME` | `gb10-vllm-muse-diffbot` | the container |
| `CACHE_DIR` | `~/.cache/muse-glimmer-1.5/dgx-spark` | compiled kernels |
| `MEM_PREP` | 1 | prepare memory before the start |
| `DETACH` | 0 | 1 leaves the server in the background |

Their other settings (`SPEC_SCHED`, the `G15_*` switches) pass through from the environment;
`recipe/RELEASE_NOTES.md` in their folder lists them.

## Before running it

Their code runs inside the container with the GPU. What was read before this directory was
written (revision `2be9041f`):
- **Their `serve.sh`:** no `--privileged`, no host network. The models and the stack are mounted
  read-only; only the kernel cache is writable. (Their default binds 127.0.0.1; ours binds
  `HOST`, 0.0.0.0, as the other servers here.)
  `HF_HUB_OFFLINE=1`, vLLM's usage statistics off.
- **The Spark stack's Python files:** no network calls and no package installs. The one
  subprocess is `nvcc`, building their kernels into the cache.

## What is known about it

Their figures on a Spark against Meta's vLLM recipe:

| | Meta's recipe | Diffbot |
|---|---|---|
| Decode after a 2K code prompt | 51 tok/s | 76 tok/s |
| Decode after a 32K prompt | 34 tok/s | 48 tok/s |
| Prefill of a 32K prompt | 2,550 tok/s | 4,210 tok/s |
| Agentic replay, 4 sessions | 1,209 s | 515 s |

KL to BF16: 0.0436 against Meta's NVFP4 0.0467.

An independent comparison on one Spark, from the NVIDIA forum (one harness, cold prompts,
`xhigh`) has four stacks: Diffbot's, tonyd2wild's, Meta's vLLM recipe and TensorFold.
- **At 512K:** Diffbot's prefills at 2,151 tok/s against 430 for tonyd2wild's and 786 for
  Meta's recipe. It decodes at 59 tok/s against 21 and 27.
- **Eight streams of 512K:** 2,039 s against 9,751 s for tonyd2wild's.
- **Tool use** (tool-eval-bench, one trial): all four at 183-187 of 192.

That comparison is someone else's harness; ours is `../bench`.

## Measured here

In `../vllm-muse-glimmer` (stock vLLM, no draft trees), Diffbot's drafter alone did worse than
Meta's on code and the same on Russian (`lora_check`, effort high, one stream):

| Drafter | Code tok/s | Accept | Russian tok/s | Accept |
|---|---|---|---|---|
| Meta, 15 drafts | 61.6 | 5.19 | 35.9 | 3.02 |
| Diffbot, 23 drafts | 43.7 | 3.57 | 36.7 | 3.02 |

The drafter is made for their stack: the stock-vLLM run above measures it out of place.

The two stacks side by side (`../bench/perf.py`, 2026-12-27, one Spark, each server freshly
started; ours is `../vllm-muse-glimmer` with Meta's drafter and the default LoRA loaded). The
middle column is Diffbot's stack started with `LORAS=hooks=...`, measured on the base model: what
LoRA mode (their fused prompt kernels off, vLLM's LoRA layers in) costs every request; the
adapter's own requests run the same kernels.

| | Diffbot's stack | the same, `LORAS` | `../vllm-muse-glimmer` | Diffbot / ours |
|---|---|---|---|---|
| Decode, code, one stream | **58.6 tok/s** (4.80 a step) | 58.3 (5.05) | 52.8 (4.42) | +11% |
| Decode, "Russian" prose, one stream | **45.4** (3.71) | 45.1 (3.91) | 34.0 (2.81) | +34% |
| Decode, English prose, one stream | **49.0** (4.02) | 45.3 (3.96) | 33.1 (2.78) | +48% |
| Aggregate, 4 streams | **183** | 163 | 152 | +20% |
| Aggregate, 8 streams | 188 | 170 | **253** | -26% |
| Aggregate, 16 streams | 190 | 188 | **361** | -48% |
| Aggregate, 32 streams | 196 (queued: 16 at a time) | 191 | **456** | -57% |
| Prefill, 8K | **3,902 tok/s** | 3,075 | 2,254 | 1.7x |
| Prefill, 32K | **4,168** (TTFT 7.8 s) | 3,204 (10.2 s) | 2,147 (15.3 s) | 1.9x |
| Prefill, 100K | **3,745** (TTFT 27 s) | 2,932 (35 s) | 1,782 (57 s) | 2.1x |
| One stream's decode during a 32K prefill | **11.0 tok/s**, longest pause 1.2 s | 6.1, 1.4 s | 1.4, 4.1 s | |
| TTFT, short prompt | 278 ms | 286 ms | 264 ms | |

**LoRA mode costs Diffbot's stack ~22% of its prefill and ~11% at 4 streams; single-stream decode
stays.** It still prefills 1.4-1.6x faster than `../vllm-muse-glimmer` and decodes 10-37% faster
at one stream. The `LORAS` run reached the GPU's thermal limit within 2 °C on the 100K prompt and
at 32 streams (clock 2,262-2,392 MHz against ~2,480), so its last rows may be a little low.

**What it means:**
- **One to four sessions, long prompts (agents, coding, long documents):** Diffbot's stack is
  ahead everywhere: decode +11-48%, prefill about twice as fast past 8K.
- **Eight and more streams:** ours is 1.3-2.3x ahead. Theirs flattens at ~190 tok/s from 8
  streams: draft trees stop at 4 requests, their verify kernels take only 23 or 15 drafts, and
  `MAX_SEQS` is 16.
- **The "Russian" row measures Muse's English reasoning on a Russian prompt** (7-10% Cyrillic:
  Muse's template ignores `enable_thinking`, so `perf.py`'s "thinking off" still thinks). That
  holds for both stacks, so the comparison stands; Russian answers themselves are `lora_check`'s
  ru column.
- **The long-context rows' "answer looks wrong" is the model's**, not either stack's: both answer
  "Document ..." where the probe wants "OK".
- **Our drafter could go here too:** their stack takes Meta-format drafters with `NUM_SPEC=15`
  (`DRAFTER=...`). A Russian drafter trained in `../train/dflash2/` is that format.

## What it does not do

- **LoRA goes through vLLM's, with their fused prompt kernels off.** Their stack does not mention
  LoRA. vLLM puts each LoRA layer in a wrapper (the base layer inside, attribute reads passed
  through), and several of their pieces go past it: they find layers by identity, or call their
  kernels by a layer's key, so the LoRA delta would be skipped. With `LORAS` set, `serve.sh`
  turns these off (each can be set back from the shell):

  | Switch | Piece | Why |
  |---|---|---|
  | `G15_SKIP51=0`, `G15_SKIPHEAD=0` | last-layer and head skip | layer 51 found by identity: the start stops |
  | `G15_NORM_PACK=0` | joined norm + FFN pack (n87) | gate_up keyed by identity (KeyError), hands packed codes to the layer |
  | `G15_ATT_PACK=`, `G15_PACK46=` | qkv pack, 4-over-6 packer | need n87 |
  | `G15_SILU_FP4=0`, `G15_GU_FP4=0` | SiLU + down, joined gate_up | the down/gate_up LoRA would be skipped on prompts |
  | `G15_DOWN_WIDE=0` | wide down kernel | needs `G15_SILU_FP4` |

  The two precisions themselves stay: they run inside the base layer's own forward, and vLLM adds
  the LoRA on top. Prompts get ~22% slower, decode does not change (the table above).

  **The hooks adapter works here** (2026-12-27,
  `LORAS=hooks ./serve.sh`, the same as `LORAS="hooks=$HOME/.cache/gb10-train/runs/hooks/adapter"`):
  - `../train/hooks/collect.py eval --model hooks --out-dir data/diffbot`: accuracy 99.1%
    (106/107; the miss read "how is URL decoded" for "what does URL stand for"), no search on
    29 general questions, every project question searched, 1.1 calls a search. On
    `../vllm-muse-glimmer` it was 100% and 0%.
  - `../bench/lora_check.py hooks` (effort low): all five answers differ from the base, which
    repeats itself byte for byte. Code 62.1 tok/s (accept 5.76) for the base, 69.9 (6.34) with
    the adapter; Russian 25.3 (2.33) and 25.4 (2.30). On `../vllm-muse-glimmer` the same bench
    gave 56.7 and 20.4 (the handbook's §4).

  **grumd0's uncensored adapter works here too, beside hooks** (2026-12-27, `./fetch.sh lora`, then `LORAS=uncensored,hooks ./serve.sh`,
  rank cap 16, two slots). It is a rank-1 edit of `o_proj` and `down_proj` made on Meta's NVFP4 weights; here
  decode runs on those same codes, and prompts on NVFP4 (the FFN) and FP8 from BF16 (`o_proj`), so the edit
  misses only by quantization noise projected on one direction. `lora_check muse-glimmer-uncensored hooks`:
  both loaded, every answer of each differs from the base (which repeats itself byte for byte), all coherent;
  code 71.6 / 77.0 / 68.4 tok/s (base / uncensored / hooks), Russian 28.9 / 30.0 / 27.8. The bench's five
  prompts are ones the base already answers (0 of 5 refusal-like for all three), so they show the adapter is
  active and harmless to quality, not how much it uncensors: that takes prompts the base refuses. Its tok/s differ from the base's only because its answers differ: the
  drafter's acceptance depends on the text, the adapter adds no speed. Not on by default, since `LORAS` costs
  every request ~22% of the prefill.
- **Memory:** the BF16 checkpoint is read at every start (~55 GB from disk).
- **Model server:** one at a time; `serve.sh` refuses beside another.
