# Training on the Spark: Qwen4 LoRA (probe and SFT)

The ideas behind it (hooks, forks from the middle, what D keeps) and the
findings so far: [`../docs/research-notes.md`](../docs/research-notes.md).

Before any real training (the "hooks" adapters, niche extenders, a Russian
DFlash2 draft), one question: does a LoRA train on Qwen4-35B-A3B on one DGX
Spark, at what speed and in how much memory? `probe.sh` answers it in ~10
minutes, with the box to itself (no model server running).

```bash
cd native/train
./probe.sh                    # FP8 checkpoint, LoRA r=16 on attention + GDN, 512 / 2048 / 4096 tokens
# then, to compare the numerics with the server's (any STRATEGY):
(cd ../sglang-qwen4 && ./serve.sh)                                   # another terminal
python3 qwen4_lora_probe.py compare     # scores ~/.cache/gb10-train/probe-out/base-logprobs.json
# and to close the loop, the adapter the probe trained, served:
(cd ../sglang-qwen4 && LORA="probe=$HOME/.cache/gb10-train/probe-out/adapter" ./serve.sh)
python3 ../bench/lora_check.py probe --runs 0
```

## Training: `sft.py`

```bash
./run.sh sft.py --data /path/base.jsonl --eval /path/eval.jsonl --name trunk
./run.sh sft.py --fork ~/.cache/gb10-train/runs/trunk/fork --grow-rank 16 \
    --data /path/base.jsonl:0.4 /path/niche.jsonl:0.6 --tokens 2e6 --name niche
(cd ../sglang-qwen4 && LORA="trunk=$HOME/.cache/gb10-train/runs/trunk/adapter niche=$HOME/.cache/gb10-train/runs/niche/adapter" ./serve.sh)
```

- **Data**: JSON lines, `{"messages": [...], "tools": [...], "chat_template_kwargs": {...}}`
  (OpenAI-style roles; an assistant message may carry `reasoning_content` and
  `tool_calls`) or `{"text": "..."}`. Messages go through Qwen4's own chat
  template, and the loss covers what the assistant writes: its reasoning,
  answer, tool calls and closing `<|im_end|>`, in every assistant turn (the
  template's generation blocks, `return_assistant_tokens_mask`); system, user
  and tool turns and the prefilled `<think>` are context only. Longer than
  `--seq-len` (4096): cut, and counted in the log.
- **Mixing**: `--data FILE:WEIGHT ...` gives each source WEIGHT's share of the
  training tokens (sampled with replacement past one pass); without weights,
  one shuffled pass over all of it. `--tokens` sets the length.
- **Batches**: one example a forward (no packing: no attention leaks between
  examples), gradients accumulated to `--batch-tokens` (16K) input tokens a
  step, the loss weighted per loss token.
- **Schedule**: WSD, warmup 3%, decay over the last 20% (`--decay-shape sqrt`
  by default). Where the decay starts, the run saves `fork/` (adapter,
  optimizer, step, learning rate): the middle the niche extenders branch from.
- **`--fork DIR`**: a decay-only run from that point on this run's `--data`
  (the base mixed with a niche), from the fork's learning rate to zero.
  **`--grow-rank N`** first adds N ranks exactly (A' = [A; A_new],
  B' = [B, 0], alpha scaled with r): the fork's function is unchanged, the
  niche gets room of its own, the optimizer starts fresh.
- **`--resume DIR`**: continue a run from its `last/` (saved every
  `--save-every` steps).
- **Out** (`~/.cache/gb10-train/runs/NAME`): `adapter/` (PEFT, targets by name,
  ready for `LORA=`; `serve.sh` fuses the GDN projections), `fork/`, `last/`,
  `log.jsonl`, `run.json` (arguments, data counts, eval losses).
- `--dry-run` tokenizes and prints the plan (examples, tokens, loss tokens,
  cuts, steps, hours at the model's measured speed) without loading the model.
- **Muse Glimmer 1.5**: the same script, picked by the model directory's
  `config.json`; `../vllm-muse-glimmer/train/sft.sh` runs it in that lane's image
  on the dequantized NVFP4 base. LoRA on `self_attn.{q,k,v,o}_proj` and
  `mlp.{gate,up,down}_proj` (`--targets attn,mlp`), the MLP inputs fake-quantized
  to NVFP4 under the adapters (`--no-fakequant` to skip), tool-call arguments
  parsed to objects for its template, adapters recorded against Meta's NVFP4
  checkpoint (`LORAS=` in `../vllm-muse-glimmer/serve.sh`). ~94 tok/s at 4K.
  Checked on CPU by `../vllm-muse-glimmer/train/test_sft_cpu.py`.

`run.sh` mounts the checkpoint, this repository (read-only) and
`~/.cache/gb10-train`; put data in the repository or the cache, or name its
directory in `MOUNTS`. Checked here on CPU on a tiny random Qwen4 (trunk with
eval and fork, a fork with `--grow-rank`: its first eval equals the trunk's at
the fork exactly, a plain fork, a resume; the adapters fuse for SGLang).

## Measured (2026-12-04, FP8 checkpoint, LoRA r=16 on 130 modules)

Everything runs as hoped: the FP8 experts through the finegrained-fp8 Triton
kernel (`FP8Experts`, grouped_mm), GDN through flash-linear-attention (no
fallback warning), 130 modules wrapped, 14.3M trainable parameters.

| | 512 tokens | 2048 | 4096 |
|---|---|---|---|
| train (fwd + bwd + AdamW, batch 1, checkpointing) | 2.53 s/step, 202 tok/s | 5.87 s, 349 tok/s | 10.58 s, 387 tok/s |
| peak allocated | 57.1 GiB | 62.4 GiB | 69.5 GiB |
| lowest MemAvailable | 52.5 GiB | 47.6 GiB | 39.3 GiB |
| loss over 5 steps | 0.700 -> 0.539 | 0.116 -> 0.067 | 0.028 -> 0.014 |

Load: 310 s, 55.2 GiB allocated (MemAvailable dipped to 14.9 GiB while
loading). The loss falls every step (the same sequence; the long ones repeat
the probe's text, hence the low values); the lora_B gradients are non-zero.
Activations cost ~3.5 GiB per 1K tokens on top of the weights, so ~8K-token
sequences should still fit. At ~390 tok/s a LoRA trains ~1.4M tokens an hour,
~33M a day: a few million tokens of "hooks" data is an overnight run.
(Forward-only tok/s is not meaningful here: each length's first pass compiles
its Triton kernels.)

## Locating a logprob mismatch

The first `compare` (2026-12-04): median |difference| 0.007, but 6.7% of the
tokens off by more than 0.5, also likely ones (-0.49 against -3.40), and less
in the first 15 positions than later. The KV cache format cannot be it: these
are prefill logprobs, computed from the fresh K/V of one pass (FP4 and BF16
KV gave identical numbers). Dumps from other setups, compared pairwise:

```bash
# from native/sglang-qwen4; the dumps go next to base-logprobs.json (~/.cache/gb10-train/probe-out)
./serve.sh                                                  # 1. the server as it is
python3 ../train/qwen4_lora_probe.py compare --save sglang.json --name sglang
SSM_DTYPE=float32 ./serve.sh                                # 2. the model config's GDN state dtype (decode on triton)
python3 ../train/qwen4_lora_probe.py compare --save sglang-ssm32.json --name sglang-ssm32
GDN_PREFILL=triton ./serve.sh                               # 3. the GDN prefill kernel
python3 ../train/qwen4_lora_probe.py compare --save sglang-triton.json --name sglang-triton
# 4. server stopped: transformers with the experts in BF16 (how much FP8 alone moves)
../train/probe.sh --dequantize --logprobs-only --tag bf16
python3 ../train/qwen4_lora_probe.py compare --against base-logprobs-bf16.json
```

(FlashInfer's GDN decode takes a bfloat16 state only, so `SSM_DTYPE=float32`
moves decode to triton by itself; prefill logprobs do not use decode.) The setup whose
dump moves toward the other side names the cause; any two dumps compare with
`compare --logprobs A.json --against B.json`.

Runs so far (FP8 checkpoint, 299 tokens; transformers against SGLang):

| SGLang setup | mean | median | middling tokens, median | > 0.5 |
|---|---|---|---|---|
| default (FlashInfer GDN, bf16 state) | 0.138 | 0.007 | 0.216 | 6.7% |
| `SSM_DTYPE=float32` | identical to the default, to the last digit | | | |
| `GDN_PREFILL=triton` | 0.130 | 0.011 | 0.224 | 7.7% |

| SGLang default against SGLang `GDN_PREFILL=triton` | 0.153 | 0.006 | 0.252 | 8.7% |

The last row settles it: SGLang moves from itself, with only the GDN prefill
kernel changed, as far as it is from transformers (max 3.8 against 2.9). The
differences are the model's own sensitivity to bf16 rounding on tokens that
sit near a tie (they bunch on middling tokens, 0.2-0.25 median, in the prose
paragraphs; code and likely tokens agree), not a mismatch of either engine:
training in transformers and serving on SGLang see the same model within the
spread SGLang has against itself. Neither the GDN state dtype (prefill keeps
the state inside the kernel; the cached dtype matters from the next chunk or
decode on) nor the prefill kernel is a fix.

`--dequantize` (BF16 experts) did not fit: the container died while loading
(~64 GiB of BF16 experts next to the FP8 n-gram table and the load buffers).

## How it runs

In the serving image (`lmsysorg/sglang:qwen4`, pinned by
`../sglang-qwen4/image.lock`), whose PyTorch and Triton already run on sm_121.
On top, once, a venv in `~/.cache/gb10-train` (the image's packages stay
visible, torch is not reinstalled): transformers 5.26.0, peft 0.22.0,
kernels 0.19.1, flash-linear-attention 0.6.1.

- **transformers 5.26.0** has `qwen4_moe` and loads Qwen's FP8 checkpoint as it
  is: the routed experts stay FP8 (`FP8Experts`, ~32B parameters in ~30 GiB)
  with an input backward (the experts are frozen; gradients go through them to
  the adapters below), the n-gram table stays an FP8 embedding (~19 GiB), and
  the attention / GDN projections, BF16 in the checkpoint, are plain
  `nn.Linear` that PEFT wraps.
- **kernels** fetches the `kernels-community/finegrained-fp8` Triton kernel from
  the Hugging Face Hub at the first FP8 matmul (network needed once; cached in
  `~/.cache/gb10-train/hf`). If no build fits this platform the probe fails at
  the first forward: `./probe.sh --dequantize` loads the experts as BF16
  instead (~64 GiB more, ~86 GiB in all; no FP8 kernel needed).
- **flash-linear-attention** gives the GDN chunked kernel with a backward
  (Triton); without it transformers falls back to its PyTorch reference, which
  is correct but slow.
- QSA attention runs as SDPA with the indexer's top-k as a mask; up to the
  indexer's 2,048-token budget that is plain dense attention.

The LoRA targets are the modules `../sglang-qwen4/` serves adapters on:
`self_attn.{q,k,v,o}_proj` in the 10 attention layers and
`linear_attn.{in_proj_qkv,in_proj_z,out_proj}` in the 30 GDN layers (130
modules). Not the MLPs: SGLang turns gate/up/down targets into LoRA buffers
for all 256 routed experts (`../sglang-qwen4/README.md`, LoRA).

## What it prints

1. load: time, the dtypes as loaded (experts, n-gram table, attention, GDN,
   shared expert), the expert implementation, memory;
2. the modules PEFT wrapped (expect 130) and the trainable parameters;
3. base logprobs of a fixed ~300-token text (B = 0: the base model), saved
   for `compare`, which scores the same ids on SGLang (`/generate`): a mean
   |difference| of ~0.01-0.05 is numerics, more is a mismatch to find first;
4. per length: forward-only tok/s, then 5 training steps (loss, gradient norm,
   s/step, tok/s), peak allocated memory and the lowest MemAvailable; the loss
   should fall (the same sequence each step) and the lora_B gradients must be
   non-zero;
5. the trained adapter, PEFT format with its targets by name, ready for
   `LORA=` (`serve.sh` fuses its GDN projections for SGLang).

Checked here (no GPU) on a tiny random Qwen4 (4 layers, transformers 5.26.0 and
peft 0.22.0 on CPU): every step runs, 13 modules wrapped as expected, the loss
falls, and the saved adapter goes through `../scripts/lora-fuse-gdn.py`.
The FP8 kernels, flash-linear-attention and the memory are what the Spark run
settles.
