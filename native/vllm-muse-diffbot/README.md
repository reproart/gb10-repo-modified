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

This directory fetches their repository at a pinned revision and runs their own
`recipe/dgx-spark/serve.sh`. It starts it the way the servers here start, so `../bench` measures
it beside `../vllm-muse-glimmer`:
- port 8888, model name `muse-glimmer`;
- memory prepared, in the foreground.

Nothing of Diffbot's is copied into this repository.

```bash
./fetch.sh                       # Diffbot's drafter + Spark stack (~2 GB), Meta's BF16 (~55 GB) and NVFP4 (17.4 GB)
./serve.sh                       # the first start compiles kernels: 5-7 minutes
export GB10_API_KEY=$(cat ~/.config/gb10/muse-diffbot.key)    # serve.sh prints this line
python3 ../bench/perf.py         # the same benches as for ../vllm-muse-glimmer
./test-lane.sh                   # serve.sh against stand-ins (18 checks)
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

Ours (`config.sh`):

| Setting | Default | What it does |
|---|---|---|
| `PORT` | 8888 | the port |
| `HOST` | 127.0.0.1 | the address it listens on (their `BIND`) |
| `SERVED` | `muse-glimmer` | the model name clients send |
| `NAME` | `gb10-vllm-muse-diffbot` | the container |
| `API_KEY` | made once, kept in `~/.config/gb10/muse-diffbot.key` (mode 600) | the bearer key |
| `CACHE_DIR` | `~/.cache/muse-glimmer-1.5/dgx-spark` | compiled kernels |
| `MEM_PREP` | 1 | prepare memory before the start |
| `DETACH` | 0 | 1 leaves the server in the background |
| `LORAS` | empty | `name=dir,...`: PEFT adapters through vLLM's own LoRA, copied under `CACHE_DIR/loras/` (an experiment, below) |

Theirs pass through from the environment; `recipe/RELEASE_NOTES.md` in their folder lists them:
- `UTIL` 0.70, `MAX_LEN` 1M, `MAX_SEQS` 16;
- `NUM_SPEC` 23 and `SPEC_SCHED`, `DRAFTER`;
- `G15_*` switches.

Meta's own drafter in their stack:
`NUM_SPEC=15 DRAFTER=/models/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant ./serve.sh`.

## Before running it

Their code runs inside the container with the GPU. What was read before this directory was
written (revision `2be9041f`):
- **Their `serve.sh`:** no `--privileged`, no host network. The port is bound to 127.0.0.1. The
  models and the stack are mounted read-only; only the kernel cache is writable.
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
started; ours is `../vllm-muse-glimmer` with Meta's drafter and the default LoRA loaded):

| | Diffbot's stack | `../vllm-muse-glimmer` | |
|---|---|---|---|
| Decode, code, one stream | **58.6 tok/s** (4.80 a step) | 52.8 (4.42) | +11% |
| Decode, "Russian" prose, one stream | **45.4** (3.71) | 34.0 (2.81) | +34% |
| Decode, English prose, one stream | **49.0** (4.02) | 33.1 (2.78) | +48% |
| Aggregate, 4 streams | **183** | 152 | +20% |
| Aggregate, 8 streams | 188 | **253** | -26% |
| Aggregate, 16 streams | 190 | **361** | -48% |
| Aggregate, 32 streams | 196 (queued: 16 at a time) | **456** | -57% |
| Prefill, 8K | **3,902 tok/s** | 2,254 | 1.7x |
| Prefill, 32K | **4,168** (TTFT 7.8 s) | 2,147 (15.3 s) | 1.9x |
| Prefill, 100K | **3,745** (TTFT 27 s) | 1,782 (57 s) | 2.1x |
| One stream's decode during a 32K prefill | **11.0 tok/s**, longest pause 1.2 s | 1.4, 4.1 s | |
| TTFT, short prompt | 278 ms | 264 ms | |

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

- **LoRA is an experiment.** Their stack does not mention it. vLLM puts each LoRA layer in a
  wrapper (the base layer inside, attribute reads passed through), and several of their pieces go
  past it: they find layers by identity, or call their kernels by a layer's key, so the LoRA delta
  would be skipped. With `LORAS` set, `serve.sh` turns these off (each can be set back from the
  shell):

  | Switch | Piece | Why |
  |---|---|---|
  | `G15_SKIP51=0`, `G15_SKIPHEAD=0` | last-layer and head skip | layer 51 found by identity: the start stops |
  | `G15_NORM_PACK=0` | joined norm + FFN pack (n87) | gate_up keyed by identity (KeyError), hands packed codes to the layer |
  | `G15_ATT_PACK=`, `G15_PACK46=` | qkv pack, 4-over-6 packer | need n87 |
  | `G15_SILU_FP4=0`, `G15_GU_FP4=0` | SiLU + down, joined gate_up | the down/gate_up LoRA would be skipped on prompts |
  | `G15_DOWN_WIDE=0` | wide down kernel | needs `G15_SILU_FP4` |

  The two precisions themselves stay: they run inside the base layer's own forward, and vLLM adds
  the LoRA on top. Prompts get slower than their figures; decode should not change much.

  `LORAS="hooks=$HOME/.cache/gb10-train/runs/hooks/adapter" ./serve.sh` serves our hooks adapter
  through vLLM's LoRA. `../train/hooks/collect.py eval --model hooks` and
  `../bench/lora_check.py hooks` tell whether it works: answers and searches as on
  `../vllm-muse-glimmer`, or byte-identical to the base.
- **Memory:** the BF16 checkpoint is read at every start (~55 GB from disk).
- **Model server:** one at a time; `serve.sh` refuses beside another.
