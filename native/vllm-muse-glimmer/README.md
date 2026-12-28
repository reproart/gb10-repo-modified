# Muse Glimmer 1.5 30B NVFP4 on vLLM, with LoRA adapters

`meta-models/Muse-Glimmer-1.5-30B-NVFP4` is Meta's dense 30B (29.6B with a 1.8B
ViT-G/14 perception encoder):
- 52 layers, three sliding-window layers (2,048 tokens) to each global one,
  gated attention, 32 / 2 heads;
- a 1M context; text, images and video in; tools; reasoning effort per request;
- quantization-aware-distilled NVFP4 (17.4 GB) with a DFlash-2 drafter (1.9 GB);
- Apache-2.0 with Meta's usage policy.

Everything we know about this model in one place (in Russian): the model, memory and long
context, our measurements, the adapter ecosystem, how to train and prepare data, open
questions: [`../docs/muse-glimmer.md`](../docs/muse-glimmer.md).

This directory runs it as the official vLLM recipe does on DGX Spark
(`vllm-project/vllm` `recipes/models/meta-models/Muse-Glimmer-1.5-30B.yaml`,
`dgx_spark_gb10: verified`): the `vllm/vllm-openai:muse-glimmer-15` image, NVFP4 and
its drafter, GMU 0.7, `--max-model-len auto`, 64 requests, the `muse_glimmer`
parsers. On top of that, **LoRA adapters on Meta's unchanged weights**. The default
adapter removes the model's refusals.

```bash
./pull.sh                     # the image (~36 GB) at the digest in image.lock
./fetch.sh                    # model, drafter, default LoRA at pinned revisions (19.3 GB)
./serve.sh                    # http://<host>:8888/v1: "muse-glimmer" (Meta's model) and
                              #   "muse-glimmer-uncensored" (the same + the LoRA); Ctrl-C stops it
GB10_TEMPLATE_KWARGS='{"reasoning_effort":"low"}' python3 ../bench/perf.py --only decode decode-ru decode-en
GB10_TEMPLATE_KWARGS='{"reasoning_effort":"low"}' python3 ../bench/lora_check.py --max-tokens 600
                              # every adapter: routed by its name, answers vs the base, decode tok/s
                              #   and the drafter's tokens per step with it (vLLM's counters)
./test-lane.sh                # serve.sh against stubs (27 checks)
./train/test-train.sh         # train/'s dequant.sh, probe.sh, sft.sh, run.sh against stubs (16 checks)
```

`lora_check.py` needs the `reasoning_effort` above: Muse's template ignores `enable_thinking`
and thinks at `xhigh` by default, so the answers would end inside the thinking.

## Pins

| | Repository | Revision |
|---|---|---|
| Image | `vllm/vllm-openai:muse-glimmer-15` | `image.lock`: `sha256:7c2f42c2f79cecbca77046bd57f0c61c43295b1d7d48cf63148d7b190f49940f` (`rm image.lock && ./pull.sh` moves to the tag's current build) |
| Model | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` | `10be8b0abc62ea899ac715f7d9ad29517b203604` |
| Drafter | `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` | `29586efd3008f8df8f0c6fd573ec283e3cd85e43` |
| Default LoRA | `grumd0/Muse-Glimmer-1.5-30B-NVFP4-OpenUncensored-LoRA` | `4479d318f7950b5dd4d5233c4840a7b7fd1aef34` |
| Diffbot's drafter (`DRAFTER=diffbot`) | `diffbot/Muse-Glimmer-1.5-30B`, `drafter/` only | `2be9041faac66e0b8eb0768fc2af0ea63382e639` |

**Diffbot's drafter** (`./fetch.sh diffbot`, then `DRAFTER=diffbot ./serve.sh`): Meta's NVFP4
drafter fine-tuned by Diffbot for agentic coding with a block of 24, Apache-2.0, the same format
and Meta's config.json. The lane serves it with 23 drafts for one request, then the usual steps
down. Its repository is a whole serving stack (vLLM plugins and kernels on another image);
only the drafter is taken here.

## The default LoRA

grumd0's adapter is OpenUncensored's abliteration edit
(`OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored`, `abliteration_edit.safetensors`)
written as a rank-1 LoRA for the NVFP4 checkpoint:
- **Size:** 7.5 MB, `o_proj` and `down_proj` of all 52 layers, FP32.
- **Effect** (its card): KLD to the base 0.008 (top-1 agreement 97.8%), AdvBench refusals 100 → 6 of 100.
- **OpenUncensored's own measurements** (the same edit): refusals 99 → 5, MMLU 87.7% both,
  drift 0.017 KL on harmless prompts.

Its author's account (r/LocalLLaMA, 2026-12):
- **Why not an uncensored checkpoint.** Uncensoring after quantization either loses the edit or the
  QAD benefits; an NVFP4 made from an uncensored BF16 model is no better than a naive
  quantization. melkorvp's uncensored NVFP4 is 0.027 KLD from Meta's NVFP4 on the author's
  corpus, against 0.008 for the adapter.
- **The other run-time route.** WaveCut's `Muse-Glimmer-1.5-30B-Uncensored-NVFP4-NInfer-all`
  applies the ablation at run time in NInfer, but the author measured NInfer ~1.5x slower on
  prefill and ~2x slower on decode than vLLM.
- **The adapter** was written by DeepSeek when the author asked whether vLLM could apply the
  edit during inference. It reproduces the ablation 1-to-1 and lets each request pick the
  uncensored path or the original one.

How the edit was made, by OpenUncensored's card:
1. **The direction.** The refusal is decided in the model's private reasoning note, so the
   direction `r` is the difference of the residual-stream means over the model's own
   reasoning tokens (128 harmful and 128 harmless prompts, layer 28), not at the last
   prompt token as usual.
2. **The norm.** Each writer's output goes through its own RMSNorm with gain `1 + w` before
   the residual add, so the projected direction is `v = (1 + w) r / |(1 + w) r|`.
3. **The edit:** `W' = (I − v vᵀ) W` on `o_proj` and `down_proj`.

As a LoRA that is `B = v`, `A = −vᵀ W`.

**Checked here.** `lora/edit_to_lora.py --check` recomputed the adapter from that edit
file and Meta's NVFP4 weights. It used layers 0, 27 and 51, which are 6 of the 104 writers,
read by HTTP range from the pinned revisions. It matched to a relative difference of
1.4e-6. The adapter holds exactly 208 tensors, A and B of `o_proj` and `down_proj` in
layers 0-51, and nothing else; its sha256 is the one its `provenance.json` gives. To check
all 104 writers on the Spark, after `./fetch.sh`:
```bash
hf download OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored abliteration_edit.safetensors \
  --revision c3dfca9ffb812d77a89ea5976565de8da79242dc --local-dir /models/OpenUncensored/edit
docker run --rm --entrypoint python3 -v "$PWD/lora:/lora:ro" -v /models:/models:ro "$(. ./config.sh; image_ref)" \
  /lora/edit_to_lora.py --base /models/meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --edit /models/OpenUncensored/edit/abliteration_edit.safetensors \
  --check /models/grumd0/Muse-Glimmer-1.5-30B-NVFP4-OpenUncensored-LoRA
```

## LoRA in vLLM for this model (read in vLLM's source, main of 2026-12-24)

- **Supported.** `MuseGlimmerForCausalLM` implements `SupportsLoRA`. The packed `qkv_proj` and
  `gate_up_proj` take adapters on `q_proj` / `k_proj` / `v_proj` and `gate_proj` / `up_proj`;
  `o_proj` and `down_proj` are plain.
- **What LoRA costs here:** with LoRA on, vLLM does not fuse q / k / v with the attention's
  output gate into one GEMM (`_can_pack_output_gate`), one more launch a layer. `LORAS=none`
  gets it back.
- **LoRA with the drafter** is allowed, with two conditions:
  - a step's batch must hold every request's drafts: `MAX_BATCHED` ≥ `MAX_SEQS` × (drafts + 1).
    `serve.sh` checks it: 8192 ≥ 64 × 16.
  - adaptive verification, tonyd2wild's choice, is refused with LoRA, so this directory uses
    the vLLM blog's batch-size schedule instead.

  The drafter runs without the adapter, so on text the adapter changes (answers the base
  would refuse) fewer drafts are accepted. `../bench/lora_check.py` measures it: its speed
  section prints the tokens per verify step for the base and each adapter.
- **Rank cap:** `--max-lora-rank` takes 1, 8, 16, 32, 64, ... `serve.sh` takes the largest `r` in
  `LORAS` and rounds it up: 1 for the default adapter, 32 with `LORA_RUNTIME=1`, for what is
  loaded later.
- **Not verified on the image.** The image `muse-glimmer-15` was built from the PR branch, not
  from that main. The first run's log says whether the adapter loaded:
  `Loaded new LoRA adapter` / `muse-glimmer-uncensored` in `/v1/models`.

## What this directory changes from the recipe you sent (`Muse_Glimmer_1.5_DGX_Spark.md`)

| | That recipe | Here |
|---|---|---|
| Image | `vllm/vllm-openai:muse-glimmer-15`, the tag | the same, pinned by digest (`image.lock`) |
| Weights | `hf download` at `main` | Meta's NVFP4 + drafter at pinned revisions, read-only mounts, `HF_HUB_OFFLINE=1` |
| LoRA | none | `LORAS` (any PEFT adapters, each its own model id), `LORA_AS_MAIN`, `LORA_RUNTIME` (load / unload while serving) |
| Drafts | fixed 15, the schedule only for many agents | the blog's schedule by default: 15 for 1-3 requests anyway, fewer when the batch grows (`SPEC_SCHEDULE=` for a fixed 15) |
| Kernels | Humming for W4A16 | the same (`HUMMING=w4a16`); `HUMMING=all` adds W4A4 (tonyd2wild: −3.0 to −5.5 ms a step, on another image) |
| KV cache | BF16, FP8 "only if needed" | `KV_DTYPE=auto` (BF16); `fp8` puts the 13 global layers in FP8 and keeps the sliding-window ones BF16 (grumd0's validated flags) |
| Port | 127.0.0.1:8000 | 8888 like every server here (`HOST=127.0.0.1` to keep it local; `API_KEY`) |
| Start | `docker run -d --restart unless-stopped` | foreground (Ctrl-C), or `DETACH=1` for that |
| Guards | `drop_caches` by hand | `mem-prep.sh` (cache dropped, memory compacted), refuses below GMU × memory + 6 GiB free, refuses a missing adapter, a bad name, a batch too small for LoRA with drafts |
| Text only | — | `LANGUAGE_ONLY=1` (no vision encoder) |

What that recipe gets right and stays here: GMU 0.7 and BF16 KV as the safe default,
`reasoning_effort` per request (the default is `xhigh`: 421 reasoning tokens for "17*23"
against 64 at `low`), and the known limits of the image (`tool_choice: "required"` is
ignored, `json_schema` returns extra fields).

## Knobs (`config.sh`, each one an environment variable)

| Variable | Default | |
|---|---|---|
| `LORAS` | `muse-glimmer-uncensored=$LORA_DIR` | `name=dir,...` or `none` |
| `LORA_AS_MAIN` | `0` | `1`: the first adapter answers to `muse-glimmer`, the base to `muse-glimmer-base` |
| `LORA_RUNTIME`, `LORA_LIBRARY`, `MAX_LORAS`, `MAX_LORA_RANK` | `0`, —, auto, auto | load adapters while serving (`POST /v1/load_lora_adapter`), the directories they may come from |
| `DRAFT`, `SPEC_K`, `SPEC_SCHEDULE` | `dflash`, `15`, `[[1,3,15],[4,15,7],[16,31,3],[32,64,2]]` | |
| `DRAFT_SAMPLE` | — | `probabilistic` or `probabilistic:S`: sampled drafts at S x the request's temperature (grumd0: `probabilistic:0.65`); for the model's default temperature 1.0, where greedy drafts are rejected more often. More GPU memory; not measured here |
| `HUMMING` | `w4a16` | `all`, `off` |
| `GMU`, `KV_DTYPE`, `MAX_MODEL_LEN`, `MAX_SEQS`, `MAX_BATCHED` | `0.7`, `auto`, `auto`, `64`, `8192` | |
| `LANGUAGE_ONLY`, `NO_VIDEO`, `ATTN_BACKEND`, `COMPILATION_CONFIG` | `0`, `0`, —, — | text only; images but no video; `--attention-backend` (`TRITON_ATTN`, `FLASHINFER`) |
| `HOST`, `PORT`, `API_KEY`, `MODEL_NAME`, `DETACH` | `0.0.0.0`, `8888`, —, `muse-glimmer`, `0` | |
| `TEMPLATE_DATE` | 0 | 0: without the template's "Current date: <today>." (it opens every prompt, so at midnight the prefix cache of every conversation is lost); a client wanting the date sends `chat_template_kwargs.current_date` or puts it in its system prompt. 1: the template's date from the server's clock |
| `EXTRA_ARGS`, `EXTRA_ENV` | — | to `vllm serve` / the container |

A request picks the adapter by `"model"`. Thinking cannot be switched off;
`reasoning_effort` is `low`, `medium`, `high` or `xhigh`, at the top level of the request or in
`chat_template_kwargs`. For `../bench/`, `GB10_TEMPLATE_KWARGS='{"reasoning_effort":"low"}'`.

## grumd0's own command (2x RTX 3080 20 GB), read for this one

grumd0 serves the same model with these settings:
- vLLM main + PR #75819, TP 2, 4 requests, 512-token batches, GMU 1.0;
- FP8 KV with the sliding-window layers left BF16, prefix caching, no video;
- FLASHINFER attention for the target, FLASH_ATTN for the drafter;
- DFlash-2 at 15 drafts, sampled at 0.65 x the temperature;
- the adapter as `muse-glimmer-openuncensored`.

What carries over to the Spark:
- **The draft sampling:** `DRAFT_SAMPLE=probabilistic:0.65`.
- **FP8 KV for the global layers:** `KV_DTYPE=fp8`.
- **No video:** `NO_VIDEO=1`.

What does not:
- **PR #75819** ("Muse Glimmer: keep the default backends for a quantized KV cache on SM86",
  branch `perf/glimmer-sm86-local-attn`) is for Ampere GPUs; GB10 is sm_121.
- **Prefix caching** is on by default in vLLM (`CacheConfig.enable_prefix_caching = True`).
- **512-token batches and GMU 1.0** are for two 20 GB cards. Here the default `MAX_BATCHED`
  8192 also has to hold 64 x 16 draft positions, which vLLM wants with LoRA.

## Expected speed on one Spark (published, not measured here)

| Source | Setup | One stream | Aggregate |
|---|---|---|---|
| vLLM blog (2026-12-21) | this image, Humming, schedule; code and math, effort medium, 1,024 tokens | 64.7 tok/s | — |
| classmethod (2026-12-19) | nightly + PR, 15 drafts, GMU 0.4, text only | 32.6 (14.6 without the drafter) | 188 at 8 |
| NVIDIA forum | SGLang, 8 drafts, BF16 KV | 53.1 | 290 at 8 |
| tonyd2wild (2026-12-19) | nightly + overlays, Humming W4A16 + W4A4, adaptive verification, FP8 KV, GMU 0.84 | 76.7 code / 54.5 prose (`drafter.py`) | 1,128 code at 32 |
| Diffbot (2026-12-24) | another image + ~70 plugin files: W4A4 prefill, FP8 attention projections, NVFP4 prompt attention, its drafter (block 24) with a 4-bit head and draft trees | 76 after a 2K code prompt, 48 after 32K (Meta's recipe there: 51 / 34) | agentic replay 2.35x Meta's recipe at 4 sessions |

**The bandwidth floor.** About 15 GB of weights plus 1.9 GB of drafter are read a step, against
~230 GB/s, so ~74 ms a step. Speed comes from accepted drafts: ~4.9 a step on code, ~4.5 on prose.

**Long prompts** are slow: ~10 s for 32K, ~65 s for 128K, ~34 min for 1M, and decode falls to ~34
tok/s after 32K of context.

The LoRA's cost on Spark has not been measured: the adapter's own work, plus the unfused output
gate. A rank-1 adapter on 104 writers reads ~7.5 MB a step against ~17 GB.

## Training adapters against the served weights (`train/`)

An adapter trained on the BF16 release and served on the NVFP4 weights spends part of itself on
the difference between the two. How large it is, measured here on 5 writers: `o_proj` of
layers 0, 27, 51 and `down_proj` of layers 0, 27, read by HTTP range from the pinned NVFP4 and
the BF16 release `4bc2b40`:

| | Relative to the BF16 weights |
|---|---|
| Meta's NVFP4 − BF16 | 0.095 |
| round-to-nearest of BF16 into NVFP4 (Meta's own block scales) − BF16 | 0.095 |
| Meta's NVFP4 − that rounding | 0.031-0.040 |
| Meta's codes equal to the rounding's | 97.6-98.4% (the rest one grid step away) |

**What it means:**
- The NVFP4 checkpoint is, to 98% of its codes, the BF16 release rounded to 4 bits with Meta's
  scales.
- What separates serving from the BF16 release is mostly that rounding itself: ~9.5% of every
  weight. QAD's own changes come on top and are small.
- The 2% of codes that differ fit BF16 rounding of the QAD model's weights crossing a grid
  boundary, so the BF16 release may be those weights rather than an untouched teacher. That
  reading is not checked.

Either way, the adapter should learn against the rounded weights. `train/` makes that base and
probes training on it:

```bash
./train/dequant.sh            # Meta's NVFP4 -> BF16 of the same values (~62 GB) into MODEL_BF16_DIR
./train/probe.sh              # load in transformers 5.27.1, fake-quantized MLP inputs, LoRA r16, steps at 512 / 2048 / 4096
./train/probe.sh --logprobs-only --no-fakequant
LORAS=none ./serve.sh         # then, on the host, the training numerics against vLLM's:
python3 train/muse_lora_probe.py compare --logprobs ~/.cache/gb10-train/muse-probe-out/base-logprobs-fq.json
python3 train/muse_lora_probe.py compare --logprobs ~/.cache/gb10-train/muse-probe-out/base-logprobs-nofq.json
LORAS="probe=$HOME/.cache/gb10-train/muse-probe-out/adapter" ./serve.sh    # the probe's adapter, served
GB10_TEMPLATE_KWARGS='{"reasoning_effort":"low"}' python3 ../bench/lora_check.py probe --runs 0
```

`dequant.sh` mounts `MODEL_BF16_DIR` writable, everything else read-only; `run.sh` mounts each
path once (docker refuses a second mount at the same point).

**`lora/dequant_base.py`** writes every tensor of the BF16 release under its name, so
transformers' `MuseGlimmerForConditionalGeneration` loads it:
- **NVFP4:** E2M1 x E4M3 block scale x FP32 tensor scale, rounded once to BF16, at most 2^-8
  relative; the largest rounding is printed.
- **MXFP8** vision layers: exact.
- **Norms and other BF16 tensors:** copied.
- **The MLPs' static input scales** go to `act_scales.safetensors`, with `provenance.json` beside
  them.

**`train/muse_lora_probe.py`** mirrors vLLM's arithmetic:
- **MLP inputs:** the base layers see NVFP4-rounded inputs (vLLM's rule: global 1 / input_scale,
  an E4M3 scale per 16, E2M1 codes; gate and up share the larger scale, as vLLM fuses them).
- **LoRA branches:** they see the BF16 input, as vLLM's LoRA layers take it
  (`requires_unquantized_input`). Gradients go straight through the rounding.
- **Targets:** q/k/v/o and the MLP of the 52 text layers, 364 modules. Not the attention's output
  gate (`self_attn.gate_proj`, which vLLM's naming would take for the MLP's gate) and not the
  vision tower, whose q/k/v share the names.

`compare` scores the same 300 tokens on the running server (`prompt_logprobs`); `--save` keeps the
server's numbers, `--against` compares two dumps (two server runs: vLLM's spread against itself).

`train/test_probe_cpu.py` runs the probe on CPU with a tiny random model of the same class
(transformers 5.27.1, peft 0.22.0). It checks:
- the fake quantization against vLLM's reference rule;
- the hooks under the adapters;
- the module output, base(fq(x)) + B A x;
- the targets, the falling loss, the saved adapter.

`lora/test_dequant_base.py` checks the conversion.

### Measured (2026-12-24, the Spark)

`dequant.sh`: 1436 tensors (468 NVFP4, 250 MXFP8) in 15 shards, 55.5 GiB, 156 MLP input scales;
largest BF16 rounding 3.83e-3 relative (the bound is 2^-8 = 3.9e-3). Loading it in transformers:
~6 minutes, MemAvailable down to 13 GiB on the way.

The probe, LoRA r16 on 364 modules (95.8M parameters), 156 fake-quantization hooks, batch 1,
activation checkpointing:

| | 512 tokens | 2048 | 4096 |
|---|---|---|---|
| train (fwd + bwd + AdamW) | 5.64 s/step, 91 tok/s | 21.4 s, 96 tok/s | 43.6 s, 94 tok/s |
| peak allocated | 58.3 GiB | 63.4 GiB | 70.2 GiB |
| lowest MemAvailable | 53.2 GiB | 46.4 GiB | 38.5 GiB |

~94 tok/s is ~340K tokens an hour. The loss fell to ~0 at 512 already: the probe repeats one
text, so the longer lengths start memorised (its "did not fall" warning means that here).

Logprobs over the same 299 tokens (|difference|, mean / median):

| | mean | median |
|---|---|---|
| vLLM against itself (two runs in a row) | 0.063 | 0.0000 |
| transformers, fake-quantized MLP inputs, against vLLM (4 runs) | 0.108-0.131 | 0.006-0.007 |
| transformers fake-quantized against BF16 inputs | 0.095 | 0.0048 |

- **The training copy matches the server** to about twice vLLM's own spread, and to the
  median almost exactly. The differences sit on unlikely tokens (logprob < -5), where vLLM
  itself moves by up to 2.7 between runs.
- **vLLM's two runs agree exactly up to position 63** and part after it. Greedy chat answers
  repeat byte for byte. Where the prefill spread comes from is not looked into.
- **Fake quantization or not** cannot be told apart at this size: one or the other sits closer to
  vLLM depending on the run. It stays on by default: vLLM does round the MLP inputs to FP4
  (`FlashInferCutlassNvFp4LinearKernel` in the log).
- **The probe's adapter, served:** routed by its name, and it moves the answers. The green-tea
  answer came back nearly word for word from the probe's text. What was trained on the
  dequantized base in transformers shows up in vLLM on NVFP4.
- **Speed with it** (`lora_check`, one stream): Russian 20.4 tok/s base, 20.0 with it
  (accept 1.78 and 2.28); code 56.7 and 67.7 (accept 5.15 and 6.08: the probe's text has the
  same LRU-cache code). The drafter's 1.78 on Russian is the model's weak spot, not the
  adapter's.

## LoRA "hooks" of our own

The default adapter shows the cheapest kind: a **directional edit**, rank 1 per writer, servable
on the official NVFP4 weights with no weight change. That is the "hook" idea of
`../docs/research-notes.md` §8b-8c, in vLLM's native form.

`lora/edit_to_lora.py` turns any edit of that shape into an adapter:
- the input is a direction `v` (or `k` orthonormal ones) and a strength `s` per writer;
- `B = V`, `A = −diag(s) Vᵀ W`, with `W` dequantized from Meta's NVFP4 (or BF16) a block of
  rows at a time;
- `--check` compares the result with an existing adapter;
- `--layers` limits it to some layers;
- `lora/test_edit_to_lora.py` runs on CPU with a stand-in checkpoint (14 checks).

The steps after it, in order:
1. **Find directions ourselves.** Read the residual stream over the model's own reasoning tokens
   for two prompt sets, as OpenUncensored did. Take the difference of means, project it through
   each writer's post-norm gain, and pass it to `edit_to_lora.py`. Beyond refusals this works for
   any contrast: a style, a language, a topic.
   - Needs: an activation capture on the Spark (transformers on the BF16 checkpoint,
     59.6 GB, or forward hooks in vLLM), and two prompt sets;
   - check: KL on harmless prompts, the target behaviour;
   - the hooks pilot's `questions.py` and `kb.py` give the topical prompt sets.
2. **Key → value hooks.** A ROME-style rank-1 update on `down_proj` maps a key (the MLP input of a
   subject token) to a value (a residual shift that recalls a fact). It is also `B Aᵀ`, so it is
   servable the same way. Many such hooks fit in one adapter, one rank each. That is the closest
   native form of "the LoRA holds cues, the ZIM holds the facts". Needs the keys' covariance from
   activations, as in step 1.
3. **Trained adapters (SFT / preference).** PEFT on the NVFP4 weights dequantized to BF16, with
   the MLP inputs fake-quantized (`train/`, next section up), served on NVFP4 via `LORAS`. spellbreak trained r = 32 on q / k / v / o this way.

### The hooks pilot on Muse (`train/sft.sh`)

The first trained adapter: `../train/hooks/` (research notes §1.1), the adapter that learns
when to search a knowledge base and what to ask, not the facts. The niche is this repository,
searched with `kb_search`. Collection and eval run against this server; training is
`../train/sft.py` through `train/sft.sh`.

```bash
cd ../train/hooks && python3 questions.py
(cd ../../vllm-muse-glimmer && NO_VIDEO=1 LORAS=none ./serve.sh)     # another terminal
python3 collect.py eval && python3 collect.py eval --arm teacher && python3 collect.py eval --arm closed
python3 collect.py collect                                            # -> data/hooks-train-muse-glimmer.jsonl
# server stopped, from this directory:
./train/sft.sh --data ../train/hooks/data/hooks-train-muse-glimmer.jsonl --name hooks --seq-len 8192 --dry-run
./train/sft.sh --data ../train/hooks/data/hooks-train-muse-glimmer.jsonl --name hooks --seq-len 8192
NO_VIDEO=1 LORAS="hooks=$HOME/.cache/gb10-train/runs/hooks/adapter" ./serve.sh
(cd ../train/hooks && python3 collect.py eval --model hooks)
```

What changed for Muse, and why, is in `../train/hooks/README.md` (Muse Glimmer 1.5 on vLLM).
`train/test_sft_cpu.py` runs `sft.py` on a tiny random Muse on CPU (14 checks).
   - Keep to the modules vLLM maps: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj` +
     `up_proj` (MLP), `down_proj`.
   - Leave out the attention's output gate (`self_attn.gate_proj`), as spellbreak did
     (`exclude_gate`): it shares the name `gate_proj` with the MLP's, and vLLM packs it
     differently.
   - Size and speed on the Spark are to be probed, as `../sglang-qwen4/train/probe.sh` did
     for Qwen4.

## Files

| File | |
|---|---|
| `config.sh` | settings, pins, helpers |
| `pull.sh` | the image, its digest into `image.lock` |
| `fetch.sh` | model, drafter, default LoRA at their revisions (`hf download`) |
| `serve.sh` | the server; `DETACH=1` in the background |
| `test-lane.sh` | `serve.sh` against stubs |
| `image.lock` | the image digest `serve.sh`, `pull.sh` and `train/run.sh` use |
| `lora/edit_to_lora.py`, `lora/test_edit_to_lora.py` | a directional edit as a PEFT LoRA on NVFP4 / BF16 weights; its test |
| `lora/dequant_base.py`, `lora/test_dequant_base.py` | the NVFP4 checkpoint as BF16 of the same values + the MLP input scales; its test |
| `train/dequant.sh`, `train/probe.sh`, `train/run.sh` | make that base; the training probe; the runner (the serving image + transformers 5.27.1 / peft 0.22.0) |
| `train/test-train.sh` | those and `sft.sh` against stubs: mounts, arguments, refusals |
| `train/muse_lora_probe.py`, `train/test_probe_cpu.py` | the probe (fake-quantized MLP inputs, LoRA, steps, logprobs vs vLLM); its CPU test |
| `train/sft.sh`, `train/test_sft_cpu.py` | LoRA SFT (`../train/sft.py`) on the dequantized base; its CPU test on a tiny Muse |
