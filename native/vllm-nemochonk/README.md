# Mistral 5 Nano Preview (NemoChonk 95B-A7B) on vLLM, by tonyd2wild's recipe

`mistralai/NemoChonk-Nano-95B-A7B-Preview` is Mistral and NVIDIA's hybrid MoE
of 2026-12-17:
- 95.2B parameters, 6.7B active;
- 72 sublayers: 32 gated linear-attention (GDP) layers, 8 sparse-MQA ("DSA")
  layers with one KV head and a top-2048 indexer, 28 MoE layers (512 routed
  experts, 10 a token, a shared expert, latent down / up projections) and 4
  dense FFN layers;
- one MTP layer, a 30-layer vision encoder, a 1,048,576-token context, tools,
  reasoning effort `low`, `high` or `max`.

The checkpoint is 63.3 GB: routed experts in MXFP4, part of the trunk in MXFP8,
the GDP and latent projections and `lm_head` in BF16. Mistral-format
`params.json` and `tekken.json`.

**License**: Mistral 5 Ecosystem Open-Weight License, a modified MIT. A Model-as-a-Service business, or one
above USD 1B yearly revenue, needs a separate commercial license from Mistral;
testing and own use do not.

Mistral's reference engine, a vLLM fork, runs Hopper and datacenter Blackwell
only: its MoE kernel needs tcgen05, which GB10 (sm_121) does not have.
[tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark)
(Apache-2.0, unofficial) patches the fork (693 lines in 11 files) to:
- send sm_121 down the Hopper route with Humming's SM12x MXFP4 MoE kernels;
- quantize the bandwidth-heavy BF16 parts at load;
- fuse the MTP draft steps into one CUDA graph.

It runs in the `vllm/vllm-omni` nightly container, which has the torch and
FlashInfer the fork wants for aarch64.

This directory does not copy the recipe. `setup.sh` clones it at a pinned commit
(`340d87d`, 2026-12-17), pins the container by digest in `image.lock` and runs
the recipe's own `install.sh`. `serve.sh` and `stop.sh` run its `start.sh` and
`stop.sh` with this directory's settings, so the recipe's code is what runs.

```bash
../scripts/mem-prep.sh idle && hf download mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --revision 8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07 \
  --local-dir /models/mistralai/NemoChonk-Nano-95B-A7B-Preview
./setup.sh                    # recipe + image (image.lock) + its install; VERIFY=1 also checks the weights' sha256
./serve.sh                    # VARIANT=E32, MTP 3, 1M context; http://<host>:8888/v1, "nemochonk-nano"
python3 ../bench/perf.py --only decode decode-ru decode-en
./stop.sh                     # ./status.sh: container, process, API, last log lines
```

The shard hashes on the Hub at that revision match the recipe's
`scripts/weights.sha256`. An install made by hand with the recipe is reused
with `NEMO_HOME=~/nemochonk ./setup.sh`, which takes its fork and venv.

## What this directory adds to the recipe

- **Port 8888 and this project's guards.** Port 8888, like every server here, so `../bench/` works unchanged.
  `setup.sh` refuses while a GPU job runs (`mem-prep.sh idle`), and `serve.sh`
  drops the page cache and compacts memory first (`MEM_PREP`).
- **A pinned recipe and a pinned image.** `serve.sh` refuses a recipe checkout at
  another commit or with local changes. The container is pinned by digest in `image.lock`, written by `setup.sh` on its
  first pull: commit it.
- **Its own container** (`gb10-vllm-nemochonk`, not the recipe's `nemochonk`). It is
  created once with its mounts; `serve.sh` makes it again when the image,
  `MODEL_DIR`, `NEMO_HOME` or the recipe's path changed, but only when no server runs in it.
- **Checks before a start:** a busy port, a server already in the container, an
  unknown variant, a missing install or checkpoint.
- **The bench.** `../bench/common.py` sends `chat_template_kwargs`, which
  this server refuses (the Mistral tokenizer path). On that HTTP 400 it retries
  once without them, with a top-level `reasoning_effort`, and keeps doing so for
  the run: `low` with thinking off, as reasoning cannot be switched off here.

`./test-lane.sh` checks `serve.sh` and `stop.sh` against stubs (13 checks, no GPU):
- the recipe gets this directory's values and serve.sh's extra arguments;
- each refusal above;
- the container rule.

## Knobs (`config.sh`, each one an environment variable)

| Variable | Default | |
|---|---|---|
| `VARIANT` | `E32` | `E32`: INT4 g32 (MSE-clipped) for the GDP, dense FFN, shared-expert, MTP and `lm_head` weights; SparseMQA and the MoE latent projections kept in MXFP8. `E`: the same at group 16. `B`: 8-bit MXFP8. `stock`: as shipped. `A`, `S2`, `C`, `C_MX8HEAD`, `D`, `D16`: the recipe's README |
| `MTP`, `MTP_TOKENS` | `1`, `3` | 3 drafts beat 4 on GB10 in the recipe's runs |
| `MAXLEN` | `1048576` | the full context |
| `MAXSEQS` | `16` | requests at once; more queue |
| `MAXBATCHED` | `8192` | tokens per scheduler step |
| `GMU` | `0.75` | ~5.1-5.4M KV tokens at E32 with MTP 3; ~25 GB left to the system |
| `PORT` | `8888` | the recipe's server binds 0.0.0.0 and takes no API key |
| `NEMO_HOME`, `RECIPE_DIR` | `~/.cache/gb10-vllm-nemochonk/{nemo,recipe}` | the recipe's workspace (fork, venv, caches, logs) and checkout |

Extra arguments to `serve.sh` go to `vllm serve`. They must be plain words, because the
recipe passes them through `bash -c` unquoted.

The variants, by the recipe's own measurements:
- **Decode, one stream with MTP 3:** 24 prompts, 600 tokens, `reasoning_effort` low.
- **KL to stock:** 50 prompts, 9,872 positions; stock against itself is the noise floor.

| Variant | Bytes read per token | Decode, 1 stream (MTP 3) | 4 streams, aggregate | Top-1 agreement / mean KL to stock | GSM8K-300 |
|---|---|---|---|---|---|
| E32 | 3.87 GB | 71.5 tok/s | 90.8 | 0.945 / 0.028 | 294 |
| E | 4.34 GB | 68.1 | 81.8 | 0.954 / 0.020 | — |
| B | 5.41 GB | 52.0 | 74.9 | 0.965 / 0.010 | 293 |
| stock | 8.21 GB | 29.3 | 51.2 | 0.977 / 0.0047 (noise) | 291 |

## Measured here

2026-12-19, the recipe as is: its `start.sh`, E32, MTP 3, port 8000. Measured
with `../../bench/perf.py` (the copy at the repository root, with a local
`chat_template_kwargs` fallback). Thinking could not be switched off, so the
decode rows ran at `reasoning_effort` low.

| | |
|---|---|
| Time to first token, short prompt | 300 ms median |
| Decode, code, 700 tokens | 63.1 tok/s median (59.3-66.5), 2.1-2.36 tokens a step (MTP accept 37-45%) |
| Concurrency, 300 tokens a stream | 55.9 / 87.3 / 127.1 / 178.8 / 232.0 tok/s aggregate at 1 / 2 / 4 / 8 / 16 streams; 24 and 32 queue (`MAXSEQS=16`), 221-238 |
| Prefill, unique prompts | 1,998 tok/s at 2.1K, 3,052 at 8.2K, 3,259 at 32K, 3,019 at 101K |
| GPU | 46-66 °C, 2,398-2,405 MHz, no throttling |

That is within ~12% of the recipe's 71.5 tok/s on one stream (its prompts mix
categories at 600 tokens). Its 60 / 89 / 126 / 168 / 220 tok/s aggregate and
3,208 / 3,341 tok/s prefill agree with ours. Next to the other lanes:
- **Code:** Qwen4-35B-A3B on `../sglang-qwen4/` decodes 65 tok/s with MTP and a 32K
  draft list, 91 with DFlash2. This model is close at three times the parameters.
- **Long prompts:** the prefill holds ~3,000 tok/s up to 101K tokens.

Not measured yet: Russian and English prose (`decode-ru`, `decode-en`),
quality on our tasks, the other variants.

## Unknowns and limits

- **E32 moves the output.** Its KL to stock is 0.028, six times the noise floor, and the
  top-1 token agrees 94.5% of the time against 97.7%. GSM8K does not show it
  (294/300). Russian, with more rare tokens through an INT4 `lm_head`, may. `E`
  or `B` are closer at 5% or 25% less speed; the recipe's `eval/kl.py`
  compares any variant with stock.
- **Reasoning cannot be switched off.** The Mistral tokenizer path takes `low`, `high` or
  `max` (HTTP 400 for `none`) and refuses `chat_template_kwargs`. `low` still
  writes ~40-50 reasoning tokens, so time to the first answer token is above the
  measured first-token time, which counts reasoning.
- **`decode-ru` may flag a row as not Russian.** The streamed text it checks includes the
  reasoning, which may be in English.
- **Fragile stack:**
  - a nightly vllm-omni image (pinned here by digest);
  - the fork at a pinned commit, editable, on precompiled CUDA 13.2 wheels, while
    DGX OS's driver 580 is CUDA 13.0. Hence the recipe's `TORCH_SDPA` for the
    vision encoder and no Marlin kernels (`cudaErrorUnsupportedPtxVersion`).

  A driver update may change what works.
- **No DFlash2 draft yet**, only the MTP layer: 2.3 tokens a step on code here,
  against 2.9 for Qwen4's MTP.

## Files

| File | |
|---|---|
| `config.sh` | settings, the recipe and model pins, the helpers |
| `setup.sh` | recipe at `RECIPE_COMMIT`, image pinned in `image.lock`, the recipe's `install.sh`, `VERIFY=1` weights check |
| `serve.sh`, `stop.sh`, `status.sh` | start (returns when the API answers), stop, state |
| `test-lane.sh` | `serve.sh` / `stop.sh` against stubs |
| `image.lock` | the container's digest, written by `setup.sh` on its first pull |
