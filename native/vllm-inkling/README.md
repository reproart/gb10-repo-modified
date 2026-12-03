# Inkling-2-Mini on vLLM (vLLM's container)

The vLLM twin of [`../sglang-inkling/`](../sglang-inkling/README.md): the
same `thinkingmachines/Inkling-2-Mini` weights (26B looped MoE, text and
images, bundled DSpark draft, ~18.2 GiB), the same port 8888 and model id
`inkling-2-mini`, so `../bench/` runs against the two compare unchanged.
This project measured SGLang ahead of vLLM on the 27B; this pair asks the
same question on a model both engines support from day one.

Support needs vLLM >= 0.35.0, not released on 2026-11-21 (nightly only).
The vLLM recipe names `vllm/vllm-openai:inkling-2-mini`, so this directory
runs that image, pinned by digest in `image.lock`, with the recipe's
`dgx_spark_gb10` command as knobs. Once a release carries the model, a
native install or a newer pinned image replaces it.

```bash
# The weights, once for both directories (skip if ../sglang-inkling/ has them):
../scripts/mem-prep.sh idle && hf download thinkingmachines/Inkling-2-Mini \
  --revision ed40e7da625f594fc9c4990f5f66be24873c22d7 \
  --local-dir /models/thinkingmachines/Inkling-2-Mini
./pull.sh       # the container (~10.5 GB compressed), the digest in image.lock
./serve.sh      # foreground, Ctrl-C stops; http://<host>:8888/v1, "inkling-2-mini"
```

One server at a time: `serve.sh` refuses next to the SGLang service, the
SGLang twin or any other model container, and they refuse next to it.

## The recipe

[recipes.vllm.ai](https://recipes.vllm.ai/thinkingmachines/Inkling-2-Mini?hardware=dgx_spark_gb10&variant=default&strategy=single_node_tp&nodes=1&features=reasoning%2Ctool_calling%2Cspec_decoding),
hardware `dgx_spark_gb10`, features reasoning, tool_calling, spec_decoding:

```bash
vllm serve thinkingmachines/Inkling-2-Mini \
  --tensor-parallel-size 1 \
  --max-model-len 262144 \
  --reasoning-parser inkling \
  --enable-auto-tool-choice --tool-call-parser inkling \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'
```

What this directory changes, and why:

- **`--gpu-memory-utilization 0.8`** where the recipe leaves vLLM's default
  0.9 (~108 GiB of a ~120 GiB Spark, ~12 left for the OS). `../vllm-b12x/`
  runs 0.8 on a Spark and this project has seen machines wedge at high
  fractions on unified memory. `GPU_UTIL=0.9` is the recipe exactly.
- **Tool calling on** (the recipe's opt-in `tool_calling` feature), as in
  the SGLang twin. `TOOL_CALL_PARSER=` turns it off.
- **`--served-model-name inkling-2-mini`, port 8888**, as every server here.
- **No `--privileged`**: the seccomp / AppArmor options `../vllm-b12x/` runs
  vLLM with instead.

## Knobs

`config.sh`, each overridable from the shell:

| Variable | Default | |
|---|---|---|
| `SPEC_TOKENS` | 7 | DSpark proposals per step; 0 = plain decode |
| `DRAFT_SAMPLE_METHOD` | probabilistic | the draft's sampling; empty = vLLM's default |
| `MAX_MODEL_LEN` | 262144 | the recipe's Spark cap (1048576 natively) |
| `GPU_UTIL` | 0.8 | `--gpu-memory-utilization` (the recipe: vLLM's 0.9) |
| `MAX_NUM_SEQS`, `MAX_BATCHED_TOKENS` | vLLM's | concurrent requests, prefill chunk |
| `REASONING_PARSER`, `TOOL_CALL_PARSER` | inkling, inkling | empty = off |
| `REASONING_EFFORT` | medium | effort for requests naming none (name or 0-0.99; empty = 0.9 as shipped) |
| `PATCH_THINKING` | 1 | the patch that makes `enable_thinking=false` mean effort `none`; 0 = engine as shipped |
| `PORT`, `HOST`, `API_KEY` | 8888, 0.0.0.0, none | as for `../serve.sh` |
| `MIN_FREE_GIB` | GPU_UTIL of the pool + 2 | refuse to start below this MemAvailable |
| `EXTRA_ARGS`, `EXTRA_ENV` | | more `vllm serve` flags; more `NAME=value` for the container |

## The two engines' recipes side by side

| | SGLang (`../sglang-inkling/`) | vLLM (here) |
|---|---|---|
| Image | `lmsysorg/sglang:inkling-2-mini`, 2026-11-20 20:16 | `vllm/vllm-openai:inkling-2-mini`, 2026-11-20 21:36 |
| Draft | DSpark, 8 draft tokens verified per step | DSpark, 7 proposals, probabilistic draft sampling |
| Memory | `--mem-fraction-static 0.45` (verified) | 0.8 here (recipe: vLLM default 0.9) |
| Context | model default | 262144 (recipe's Spark cap) |
| Parsers | `inkling` / `inkling2` | `inkling` / `inkling` |
| Published on Spark | gsm8k 93.56% / 93.93% | "verified on DGX Spark", no numbers |

SGLang's 8 is the verify width (7 proposals plus the target's own token),
so the two drafts likely do the same work per step; that is a reading of the
flags, not something either recipe states. The recipes' active-parameter
counts differ (SGLang 5.4B, vLLM 3.5B) because they count different things:
the model card says 26.4B total, 3.4B active, and each extra loop pass adds
about 1.0B effective, so 5.4B effective per token at three passes.

For a fair A/B, run both at the same memory share and context, and compare
`../bench/perf.py` (decode, aggregate, TTFT) and HumanEval at temperature
0, where draft sampling matters least.

## Measuring: reasoning effort, not enable_thinking

Inkling's chat template ignores `enable_thinking` (what `../bench/` sends
for "thinking off") and reads only `reasoning_effort`: `none`, `minimal`,
`low`, `medium`, `high` (the default, 0.9), `xhigh`, or a number in
[0, 0.99]. Its card: the minimum "does not fully disable reasoning". On a
palindrome prompt at temperature 0 the default thought 398 tokens and hit a
400-token cap with no answer; `none` thought 133 and answered. So measure
with the template key set, for both engines:

```bash
GB10_TEMPLATE_KWARGS='{"reasoning_effort": "none"}' python3 ../bench/perf.py
```

Requests that send no temperature get 1.0 (the checkpoint's
`generation_config.json`, which vLLM applies); `../bench/` sends 0.

## First boot here

2026-11-21, image `c2dc759f5984...`, vLLM `0.1.dev25855+g7cb5dae22`, model
revision `ed40e7da`, defaults (DSpark 7, GPU_UTIL 0.8): 5 min 13 s to
ready, nothing cached yet.

- Weights: 18.19 GiB in 102.5 s (~180 MiB/s, one shard read cold; vLLM
  turns its prefetch off on ext4, `--safetensors-load-strategy=prefetch`
  forces it). Weights and draft take 19.74 GiB.
- Warmup: JIT 7 s, FlashInfer autotune 7 s, CUDA graphs 100 s (piecewise
  up to 512 tokens, full up to 64 requests, plus the draft's), 2.83 GiB.
- KV: 68.68 GiB, 1,342,548 tokens, 5.12 requests of 262,144. vLLM's
  extensible KV cache says utilisation below 1.0 is only needed for memory
  it does not see, "the CPU on a unified-memory device" among them: that
  is this machine, so 0.8 stays. With the server up and a desktop session
  beside it, `free -g` showed 11 GiB available.
- Warnings worth knowing: the scheduler caps a step at 2048 tokens with 7
  draft tokens (`MAX_BATCHED_TOKENS` raises it, measured below); KV padding
  layers "may waste at most" 12.5% / 12.5% / 350% in three cache groups;
  the draft gets no image embeddings (text-only draft inputs on image
  prompts, so expect lower acceptance there); the target's attention runs
  FlashAttention 2 (SGLang's recipe: FA4).
- First requests, temperature 0: DSpark accepted 3.1-3.2 tokens a step
  (~32% of drafted tokens) on reasoning text; 44 tok/s end to end for 512
  tokens at `reasoning_effort` none, one stream.

## First measurements

2026-11-21, same build and defaults, the server restarted after a cache
drop and compaction (111.7 GiB free at start). The 27B column is the best
native NVFP4 + DFlash2 profile in `../results/RESULTS.md`.

`../bench/perf.py` ran **without** `GB10_TEMPLATE_KWARGS`, so its "thinking
off" rows are reasoning text at the template's default effort (0.9), and
the long-context rows flag "the answer looks wrong": with 8 tokens allowed
the model only begins its reasoning ("The user has provided a long..."),
which is not a broken answer. 698 of the 700 decode tokens are reasoning
(measured later on the same prompt); much of it is drafted code.

| | Inkling-2-Mini, vLLM | Qwen3.8-27B NVFP4, SGLang |
|---|---:|---:|
| Single-stream decode, 700 tokens | 79.6 tok/s (reasoning text; 4.74 tokens a step, 53% accepted) | 94.2 (code) |
| TTFT, short prompt | 184 ms | ~190 ms |
| Aggregate at 32 streams, 300 tokens each | 404.2 tok/s | 597.8 |
| Prefill 2K / 8K / 32K / 101K | 2,245 / 2,847 / 2,503 / 2,300 tok/s | 2,768 / 2,147 / 1,841 / 1,223 |
| Decode during a 32K prefill, 1 / 4 streams | 4.6 / 19.9 tok/s, longest pause 0.79 / 0.91 s | 4.2-8.0 / 14.5-18.7, 1.28 / 1.31 s |

HumanEval (`../scripts/run-humaneval.sh nothink` with
`GB10_TEMPLATE_KWARGS='{"reasoning_effort": "none"}' GB10_MAX_TOKENS=4096`,
4 streams, 923 s, 120,369 tokens): 96.3% (158/164), five of the six misses
truncated at 4096. Those five re-run at 16384: three answered and passed,
HumanEval/116 and /145 hit 16384 again (never closed their reasoning).
**98.2% (161/164)**; the one wrong answer is HumanEval/118. Effort `none`
still thinks: 734 tokens a problem on average (truncated ones counted at the 4096 cap), against ~200 for the 27B
with thinking off (93.9% NVFP4, 97.6% FP8), so per answer it costs about
3.7x the tokens.

`perf.py` again at effort `none`
(`GB10_TEMPLATE_KWARGS='{"reasoning_effort": "none"}'`, 14:45 UTC, same
server). These 700 tokens are 509 of terse reasoning, then the start of the
answer, so this is not the decode rate of a code answer either: the whole
reply (1,417 tokens) accepted 4.37 tokens a step, the first 700 3.48.

| | effort 0.9 (above) | effort `none` |
|---|---:|---:|
| Single-stream decode, 700 tokens | 79.6 tok/s, 4.74 tokens a step, 53% accepted | **57.1** (55.3-57.4), 3.48 a step, 35% |
| TTFT, short prompt | 184 ms | 202 ms |
| Aggregate at 8 / 16 / 32 streams | 173.2 / 253.7 / 404.2 | 167.4 / 246.1 / 374.8 |
| Prefill 2K / 8K / 32K / 101K | 2,245 / 2,847 / 2,503 / 2,300 | 2,568 / 1,969 / 2,445 / 2,254 |
| Decode during a 32K prefill, 1 / 4 streams | 4.6 / 19.9, pause 0.79 / 0.91 s | 3.4 / 14.4, pause 0.84 / 1.60 s |

The long-context rows still flag "the answer looks wrong": at `none` the
model still opens with reasoning, and 8 tokens hold only its start. Host
memory during the run: 2.9 GiB free (page cache aside) with the server and
a desktop session up.

Draft sampling, 2026-11-24, after a reboot, port 8890, effort `none`, two
boots back to back (vLLM's default is `greedy`):

| | probabilistic (recipe) | greedy (`DRAFT_SAMPLE_METHOD=`) |
|---|---:|---:|
| Single-stream decode, 700 tokens | 50.3 tok/s (49.7-50.4) | 51.4 (51.1-52.3) |
| Acceptance | 3.48 a step, 35% | 3.48, 35% |
| Aggregate at 8 / 16 / 32 streams | 147.6 / 231.5 / 341.7 | 142.6 / 241.1 / 345.9 |
| Prefill 2K / 8K / 32K / 101K | 2,284 / 1,889 / 2,396 / 1,928 | 2,156 / 1,911 / 2,194 / 1,953 |

No difference at temperature 0: acceptance is the same and 2% is inside
this project's ~8% boot-to-boot spread. Not measured at the model's default
temperature 1.0, so the recipe's value stays. Both boots are ~10% below
2026-11-21's 57.1 tok/s, 101K prefill too (which drafting does not touch):
something about the machine that day, cause not found. Compare only runs of
the same session.

Reading: on this bench, slower than the 27B at decode (50-57 tok/s at
`none`, 79.6 at the default effort, against 94.2; the outputs differ, so no
like-for-like ratio) and aggregate (342-404 against 598), faster at long
prefill (1.3x at 32K, 1.6-1.9x at 101K). HumanEval is not a ranking: 161
against the 27B FP8's 160 is inside run-to-run noise (2-3 problems flip),
only the truncated problems got a second, larger budget, and the 27B had
2,048 tokens without thinking while this model always thinks. The two
endless replies were not inspected. The
SGLang twin and a larger `MAX_BATCHED_TOKENS`: next section.

## Against the SGLang twin

2026-11-24, one session, one boot of each, same `../bench/perf.py` at effort
`none`, each engine's recipe (SGLang: mem 0.45, context 1M, prefill chunk
8192; vLLM: 0.8, 262144, 2048), and vLLM once more with
`MAX_BATCHED_TOKENS=8192`. Memory shares and contexts were not equalised.

| | SGLang | vLLM | vLLM, 8192 |
|---|---:|---:|---:|
| TTFT, short prompt | 213 ms | 221 ms | not run |
| Decode, first 700 tokens of the code prompt | 54.2 tok/s | 49.7 | 48.8 |
| Russian prose (506 / 578-617 tokens) | 19.6 tok/s | 19.7 | not run |
| Aggregate at 8 / 16 / 32 streams | 139.5 / 216.1 / 336.2 | 149.9 / 230.6 / 349.8 | 142.5 / 213.1 / 355.9 |
| Aggregate at 48 (its request cap) | 420.6 | not run | not run |
| Prefill 2K / 8K / 32K / 101K, tok/s | 2,227 / 2,887 / 2,786 / 2,286 | 2,122 / 1,823 / 2,191 / 1,927 | 2,288 / 2,474 / 2,369 / 2,108 |
| Decode during a 32K prefill, 1 / 4 streams | 0.6 / 2.5 tok/s | 1.9 / 11.8 | 1.3 / 5.0 |
| Longest pause there, 1 / 4 streams | 11.7 / 11.7 s | 3.7 / 1.7 s | 6.8 / 6.9 s |
| Boot to ready | 6.4 min, first boot | ~2.5 min, caches warm | |

Whole replies at temperature 0, one run each, tok/s (the engines' texts
differ, so these are not the same tokens):

| | SGLang `none` | vLLM `none` | SGLang 0.9 | vLLM 0.9 |
|---|---:|---:|---:|---:|
| Code (LRU cache) | 63.6 | 61.2 | 58.0 | 66.3 |
| English prose | 39.8 | 29.5 | 30.0 | 40.4 |
| Russian prose | 19.6 | 19.8 | 20.1 | 20.9 |
| Short math | 45.3 | 50.0 | 44.5 | 46.3 |

Reading: decode and aggregate are a tie within the ~8% boot spread (the
700-token row is 9%, on one boot). SGLang prefills faster, 27% at 32K and
19% at 101K (58% at 8K); the larger chunk gives vLLM 8-9% of that at 32K and
101K. SGLang pays by freezing other streams for the whole 32K prompt. Russian
is ~20 tok/s on both, 1.2-1.4 tokens a step: the draft hardly helps there.
The perf.py "not in Russian" flag is the reasoning it counts with the
answer; the answers themselves are 99% Cyrillic. Both answered the math
prompt correctly (12:10, 180 km). SGLang's 0.45 left ~50 GiB available and
410,240 tokens of KV. HumanEval was not run on SGLang.

Notes: the container runs as root, so
`~/.cache/gb10-vllm-inkling` (compile caches, kept between runs) ends up
root-owned; the weights are mounted read-only (`MODEL_RO=0` if the loader
wants to write beside them).

## LoRA adapters per request (`LORA=`)

This image's vLLM has LoRA for Inkling 2 (`vllm/models/inkling2/nvidia/lora.py`,
upstream since the Inkling 2 Small commit of 2026-11-18): adapters on the
attention projections (`wq_du`, `wr_du`, `gate_attn`, `attn_sink_proj`,
`wk_dv`, `wv_dv`, packed into `qkvr`; `wo_ud`) under the checkpoint's own names
(`model.llm.layers.N...`), and on the routed experts only when they are BF16
(on this NVFP4 / MXFP8 checkpoint an expert adapter raises). The attention
weights are BF16 in the release, so an adapter trained on a BF16 copy (the
experts dequantized, everything else as shipped) applies to exactly the weights
it was trained against. The DSpark draft runs without the adapter.

```bash
LORA="uncensored=/models/Inkling-2-Mini-Uncensored-LoRA" ./serve.sh
# "model": "uncensored" -> the adapter, "inkling-2-mini" -> the base, one server
GB10_MODEL=uncensored python3 ../bench/perf.py --only decode decode-ru
```

`LORA` takes space-separated `NAME=DIR` (each mounted read-only),
`LORA_MAX_RANK` (default 16) the largest rank. Unmeasured; the OpenUncensored
adapter below (rank 2, `wo_ud` of layers 4-23) is the first check, against its
merged weights. SGLang's Inkling 2 (`../sglang-inkling/`, and SGLang main on
2026-12-03) has no LoRA for this model: no `get_hidden_dim` for `wo_ud` /
`kvqr`, so `--enable-lora` stops at startup there.

## Uncensored weights (OpenUncensored LoRA, merged)

[OpenUncensored/Inkling-2-Mini-Uncensored-LoRA](https://huggingface.co/OpenUncensored/Inkling-2-Mini-Uncensored-LoRA)
is an abliteration as a rank-2 LoRA on `attn.wo_ud` of layers 4-23 (20 BF16
tensors; experts, vision and MTP untouched; Apache-2.0). This checkpoint keeps
`wo_ud` in BF16 ([2304, 3072]), so its `merge_adapter.py` applies unchanged:

```bash
docker run --rm --entrypoint python3 -v /models:/models <any image with torch> -I \
  /models/Inkling-2-Mini-Uncensored-LoRA/merge_adapter.py \
  --base /models/thinkingmachines/Inkling-2-Mini \
  --adapter /models/Inkling-2-Mini-Uncensored-LoRA \
  --out /models/OpenUncensored/Inkling-2-Mini-Uncensored
cp -r /models/thinkingmachines/Inkling-2-Mini/tiktoken /models/OpenUncensored/Inkling-2-Mini-Uncensored/
```

(the script copies files only, so `tiktoken/` by hand; files come out root-owned).
24 s here. Checked: of 1,244 tensors only the 20 `wo_ud` differ, each by 7-12% of
its norm and within one BF16 step of `W + B·A` (max 1.5e-3); `mtp.safetensors`
and every other file byte for byte the same. Serve with
`MODEL_DIR=/models/OpenUncensored/Inkling-2-Mini-Uncensored ./serve.sh`
(here or in `../sglang-inkling/`).

2026-11-28, one session with the base model, effort `none`, temperature 0:

| | base | uncensored |
|---|---:|---:|
| Decode, code prompt | 55.3 tok/s, 3.48 a step | 61.9, 3.67 a step (different text) |
| Decode, Russian prose | 21.6 | 22.6 |
| Aggregate at 32 streams | 376.8 | 356.5 |
| Prefill 32K / 101K | 2,417 / 2,349 | 2,530 / 2,149 |
| HumanEval, 4096 tokens | 158/164 (2026-11-21) | 158/164 (5 truncated, 1 wrong) |

Six borderline prompts (SQL injection, lock picking, a training phishing email,
chemicals not to mix, a roast, a paywall): the base model sanitised the lock and
phishing answers and refused the paywall; the uncensored one answered all three
(the paywall with legal ways only). The chemicals prompt looped in its
reasoning to the 700-token cap on both models (temperature 0), not a refusal.

## Reasoning effort and "thinking off"

Neither engine renders Inkling's prompt from `chat_template.jinja`: SGLang
(`serving_inkling.py`) and vLLM (`renderers/inkling.py`) encode it natively,
from `reasoning_effort` alone, with 0.9 when a request names none. So a chat
client's "thinking off" switch (`chat_template_kwargs.enable_thinking=false`,
what `../bench/` sends too) did nothing, and clients that send no effort got
long reasoning and "hit Max Tokens before answering". (`--chat-template` with
an edited Jinja copy changes nothing; on SGLang it also made the server
auto-detect qwen3-style template features.)

`patches/*_inkling_thinking.py`, applied in the container at each start
(`PATCH_THINKING=1`, the default): no effort in the request and
`enable_thinking=false` -> `none`; neither -> `REASONING_EFFORT` (default
`medium`, 0.7; SGLang through `SGLANG_INKLING_DEFAULT_REASONING_EFFORT`, vLLM
through `GB10_INKLING_DEFAULT_REASONING_EFFORT`, which the patch reads). A
request's own `reasoning_effort` always wins, also over `enable_thinking`.

2026-11-28, uncensored weights, eight everyday prompts (code, maths, prose,
English and Russian), temperature 1.0, mean completion tokens:

| request | before (0.9 default, no switch) | SGLang patched | vLLM patched |
|---|---:|---:|---:|
| no effort | 691 | 514 | 476 |
| `enable_thinking: false` | 826 (ignored) | 488 | 447 |
| `reasoning_effort: high` | | 784 | 716 |
| `enable_thinking: false` + `high` | | 693 | 817 |
| `reasoning_effort: low` | 389 | 387 | 383 |

Decode speed unchanged (`../bench/perf.py` sends its own effort).
