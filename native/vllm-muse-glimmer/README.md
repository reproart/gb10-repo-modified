# Muse Glimmer 1.5 30B NVFP4 on vLLM, with LoRA adapters

`meta-models/Muse-Glimmer-1.5-30B-NVFP4` is Meta's dense 30B (29.6B with a 1.8B
ViT-G/14 perception encoder):
- 52 layers, three sliding-window layers (2,048 tokens) to each global one,
  gated attention, 32 / 2 heads;
- a 1M context; text, images and video in; tools; reasoning effort per request;
- quantization-aware-distilled NVFP4 (17.4 GB) with a DFlash-2 drafter (1.9 GB);
- Apache-2.0 with Meta's usage policy.

This directory runs it as the official vLLM recipe does on DGX Spark
(`vllm-project/vllm` `recipes/models/meta-models/Muse-Glimmer-1.5-30B.yaml`,
`dgx_spark_gb10: verified`): the `vllm/vllm-openai:muse-glimmer-15` image, NVFP4 and
its drafter, GMU 0.7, `--max-model-len auto`, 64 requests, the `muse_glimmer`
parsers. On top of that, **LoRA adapters on Meta's unchanged weights**. The default
adapter removes the model's refusals.

```bash
./pull.sh                     # the image (~36 GB), its digest into image.lock (commit it)
./fetch.sh                    # model, drafter, default LoRA at pinned revisions (19.3 GB)
./serve.sh                    # http://<host>:8888/v1: "muse-glimmer" (Meta's model) and
                              #   "muse-glimmer-uncensored" (the same + the LoRA); Ctrl-C stops it
GB10_TEMPLATE_KWARGS='{"reasoning_effort":"low"}' python3 ../bench/perf.py --only decode decode-ru decode-en
./test-lane.sh                # serve.sh against stubs (20 checks)
```

## Pins

| | Repository | Revision |
|---|---|---|
| Image | `vllm/vllm-openai:muse-glimmer-15` | the digest in `image.lock` (written by `pull.sh`) |
| Model | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` | `10be8b0abc62ea899ac715f7d9ad29517b203604` |
| Drafter | `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` | `29586efd3008f8df8f0c6fd573ec283e3cd85e43` |
| Default LoRA | `grumd0/Muse-Glimmer-1.5-30B-NVFP4-OpenUncensored-LoRA` | `4479d318f7950b5dd4d5233c4840a7b7fd1aef34` |

## The default LoRA

grumd0's adapter is OpenUncensored's abliteration edit
(`OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored`, `abliteration_edit.safetensors`)
written as a rank-1 LoRA for the NVFP4 checkpoint:
- **Size:** 7.5 MB, `o_proj` and `down_proj` of all 52 layers, FP32.
- **Effect** (its card): KLD to the base 0.008 (top-1 agreement 97.8%), AdvBench refusals 100 → 6 of 100.
- **OpenUncensored's own measurements** (the same edit): refusals 99 → 5, MMLU 87.7% both,
  drift 0.017 KL on harmless prompts.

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
  would refuse) fewer drafts are accepted.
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
| `HUMMING` | `w4a16` | `all`, `off` |
| `GMU`, `KV_DTYPE`, `MAX_MODEL_LEN`, `MAX_SEQS`, `MAX_BATCHED` | `0.7`, `auto`, `auto`, `64`, `8192` | |
| `LANGUAGE_ONLY`, `COMPILATION_CONFIG` | `0`, — | |
| `HOST`, `PORT`, `API_KEY`, `MODEL_NAME`, `DETACH` | `0.0.0.0`, `8888`, —, `muse-glimmer`, `0` | |
| `EXTRA_ARGS`, `EXTRA_ENV` | — | to `vllm serve` / the container |

A request picks the adapter by `"model"`. Thinking cannot be switched off;
`reasoning_effort` is `low`, `medium`, `high` or `xhigh`, at the top level of the request or in
`chat_template_kwargs`. For `../bench/`, `GB10_TEMPLATE_KWARGS='{"reasoning_effort":"low"}'`.

## Expected speed on one Spark (published, not measured here)

| Source | Setup | One stream | Aggregate |
|---|---|---|---|
| vLLM blog (2026-12-21) | this image, Humming, schedule; code and math, effort medium, 1,024 tokens | 64.7 tok/s | — |
| classmethod (2026-12-19) | nightly + PR, 15 drafts, GMU 0.4, text only | 32.6 (14.6 without the drafter) | 188 at 8 |
| NVIDIA forum | SGLang, 8 drafts, BF16 KV | 53.1 | 290 at 8 |
| tonyd2wild (2026-12-19) | nightly + overlays, Humming W4A16 + W4A4, adaptive verification, FP8 KV, GMU 0.84 | 76.7 code / 54.5 prose (`drafter.py`) | 1,128 code at 32 |

**The bandwidth floor.** About 15 GB of weights plus 1.9 GB of drafter are read a step, against
~230 GB/s, so ~74 ms a step. Speed comes from accepted drafts: ~4.9 a step on code, ~4.5 on prose.

**Long prompts** are slow: ~10 s for 32K, ~65 s for 128K, ~34 min for 1M, and decode falls to ~34
tok/s after 32K of context.

The LoRA's cost on Spark has not been measured: the adapter's own work, plus the unfused output
gate. A rank-1 adapter on 104 writers reads ~7.5 MB a step against ~17 GB.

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
3. **Trained adapters (SFT / preference).** PEFT on the BF16 checkpoint, served on NVFP4 via
   `LORAS`. spellbreak trained r = 32 on q / k / v / o this way.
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
| `lora/edit_to_lora.py`, `lora/test_edit_to_lora.py` | a directional edit as a PEFT LoRA on NVFP4 / BF16 weights; its test |
