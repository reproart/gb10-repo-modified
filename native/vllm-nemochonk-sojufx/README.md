# Mistral 5 Nano Preview (NemoChonk 95B-A7B) on sojufx's recipe

[sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark](https://github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark)
(Apache-2.0) is a second recipe for the model [`../vllm-nemochonk`](../vllm-nemochonk/README.md)
serves with tonyd2wild's. The pieces:
- **His checkpoint** [`sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4`](https://huggingface.co/sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4)
  (66.3 GB): the experts repacked to NVFP4, the BF16 trunk quantized to NVFP4 at load.
- **Engine:** Mistral's vLLM fork with his sm_121 diffs, in an image his `build.sh` makes from
  public sources.
- **Decode experts:** his own sparse 4-bit kernel for steps of 1-8 tokens. It skips the weights
  multiplied by the ~83% zero activations of the clamped ReLU², and runs beside the rest of the
  layer.
- **Head:** FP8, screened by a 2-bit copy.
- **Drafter:** MTP depth 1 on a 32K-vocab head.
- **Adaptive top-k:** 6-10 experts a token.

His defaults are 4 requests at once and a 1M context. This directory clones the recipe at a
pinned commit, downloads his checkpoint at a pinned revision, runs his `build.sh`, and starts
his `start.sh` the way the other servers here start:
- port 8888, every address, no key;
- model `nemochonk-nano`, as in `../vllm-nemochonk`;
- memory prepared before the start;
- in the foreground.

Nothing of his is copied into this repository.

```bash
./fetch.sh                       # his recipe, his checkpoint (66.3 GB), the image (~50 GB, 20-30 min)
./serve.sh                       # his defaults; the first start: ~1 min head screen, then 5-10 min
TRUNK=mixed ./serve.sh           # his settings pass through (below)
python3 ../bench/perf.py         # as for ../vllm-nemochonk
./test-lane.sh                   # serve.sh and fetch.sh against stand-ins (25 checks)
```

Stop the other model server first (one pool of memory); `serve.sh` refuses otherwise. Disk:
`fetch.sh` refuses with less than 70 GB free for the weights and 60 GB for the image build.

## What is pinned

| | Where | Pin |
|---|---|---|
| Recipe | `github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark` | `6da1891c8f8c5363a510f04f4d7a016e88eb3832` (2026-12-26) |
| Checkpoint | `sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4` | `7978c891eb53152bd3b0c45b94b46752d81ba2b2` |
| Engine | Mistral's fork, his `build.sh` | `16916ca8`, the vLLM wheel `5443de9e` |
| Base image | his `docker/Dockerfile` | `lmsysorg/sglang@sha256:ee7b5f2e…` |
| Our image tag | `IMAGE` | `gb10-nemochonk-sojufx:6da1891c` (the recipe's commit) |

## How it starts

His `start.sh` builds the server's `docker run` from his settings. Here it runs with a stand-in
for docker on PATH:
- his other docker call (the one-time 2-bit head screen, `docker run --rm`) goes to the real docker;
- the server's `docker run -d --name` is recorded.

`serve.sh` then changes three things in that command and runs it:

| | His | Here |
|---|---|---|
| Address | `127.0.0.1:8000` | `HOST:PORT`, 0.0.0.0:8888 |
| Model name | `nemochonk` | `SERVED`, `nemochonk-nano` |
| Restart policy | `--restart unless-stopped` | dropped (in the foreground); kept with `DETACH=1` |

Without a restart policy, a reboot never starts it beside another server. `API_KEY` and
`EXTRA_ARGS` go to his `start.sh` as its arguments, which it appends to `vllm serve`. If his
command changes shape, `serve.sh` refuses instead of guessing.

## Settings

Ours, in `config.sh`:

| Setting | Default | What it does |
|---|---|---|
| `PORT`, `HOST` | 8888, 0.0.0.0 | where it listens |
| `SERVED` | `nemochonk-nano` | the model name clients send |
| `API_KEY` | empty | empty = no key |
| `EXTRA_ARGS` | empty | more `vllm serve` flags |
| `RECIPE_STATE` | `~/.cache/gb10-vllm-nemochonk-sojufx/state` | his `STATE_DIR`: the head screen and autotune results |
| `MODEL_DIR` | `/models/sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4` | his checkpoint |
| `MEM_PREP`, `MIN_FREE_GIB`, `DETACH` | 1, MEMORY x memory + 4, 0 | as the other servers here |

His, passed through from the shell (his `start.sh` has them all):

| Setting | His default | |
|---|---|---|
| `MEMORY` | 0.83 | `--gpu-memory-utilization`; leaves ~13 GB, a KV pool of ~6.3M tokens |
| `SEQS` | 4 | requests at once; his expert kernel covers decode steps of 1-8 tokens, CUTLASS above |
| `CONTEXT` | 1048576 | |
| `TRUNK` | `nvfp4` | `mixed` (ten blocks FP8) or `fp8` (every trunk linear FP8): less drift, slower |
| `TOPK` | `adaptive` | 6-10 experts a token; `full` = always 10, the model's own routing |
| `MTP` | 1 | draft tokens a step; 0 = off |
| `SPARSE_EXPERTS`, `OVERLAP`, `KEEP_ROWS`, `FP8_HEAD`, `Q2_HEAD`, `B12X`, `DRAFT_VOCAB`, `DRAFT_SAMPLING`, `AUTOTUNE`, `GDP_FAST`, `PREFILL_CHUNK` | his | his README describes each |

## His numbers (his README, not measured here)

His bench: "write a CLI task manager with tests" and "write a 900-word narrative", 512 tokens,
temperature 0, effort `high`. `../vllm-nemochonk`'s numbers are `perf.py`'s (effort `low`,
700 tokens), so the two columns compare only roughly:

| | His recipe | `../vllm-nemochonk` (E32, MTP 3) |
|---|---:|---:|
| One stream, code / prose | 91.9 / 91.6 tok/s | 63.1 (code) |
| 4 streams, aggregate | 204.0 / 204.6 | 127.1 |
| 16 streams | (4 at most by default) | 232.0 |
| Prefill | ~4,540 tok/s at 22K | 3,259 at 32K |

**Quality, his.** These are KL to his own reference: the BF16 trunk with his NVFP4 experts, not
Mistral's MXFP4 checkpoint. `../vllm-nemochonk`'s 0.028 for E32 is to stock, so the two do not
compare directly.

| Trunk | KL |
|---|---:|
| `nvfp4` (default) | 0.089 |
| `mixed` | 0.071 |
| `fp8` | 0.029 |

He has not measured KL again with his sparse kernel. Adaptive top-k changes the output too. His
488-question eval scores 485.

**Not known for here:**
- Russian prose.
- The pauses of other streams during a long prompt.
- Quality on our tasks.

The two recipes run different checkpoints, so `../bench/kl_check.py` cannot compare them; use
`perf.py`, GSM8K and your own questions.

**From his notes on agent clients.** Hermes replays earlier reasoning as both `reasoning` and
`reasoning_content`, and the Mistral path renders both into the prompt. His proxy strips them.
This holds for `../vllm-nemochonk` too.
