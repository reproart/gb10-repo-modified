# Inkling-2-Mini on SGLang (LMSYS container)

`thinkingmachines/Inkling-2-Mini` is Thinking Machines' looped
Mixture-of-Experts model: 26.4B parameters, 3.4B active (5.4B effective
per token with the loop's three passes, as its card counts), text and image
input, Apache-2.0. 24 layers of 128 routed experts (top-8, no shared
expert); layers 6-17 run three passes per token, so every token makes 48
layer visits. Routed experts are NVFP4 in layers 0-19 and MXFP8 in 20-23. A
3-layer DSpark draft head is bundled in the checkpoint. ~18.2 GiB on disk.

SGLang support is not in a release yet: it is
[sgl-project/sglang#51926](https://github.com/sgl-project/sglang/pull/51926)
(open on 2026-11-21, the day this directory was written). The cookbook names
one runtime for DGX Spark, LMSYS's `lmsysorg/sglang:inkling-2-mini` image, so
this directory runs that image, pinned by digest in `image.lock`, with the
cookbook's DGX Spark recipe as knobs, the way `../vllm-b12x/` runs its
model's container. When a release carries Inkling-2-Mini, it moves to
`../models/inkling-2-mini.sh` with a lock file like every other profile, and
this directory goes.

```bash
../scripts/mem-prep.sh idle && hf download thinkingmachines/Inkling-2-Mini \
  --revision ed40e7da625f594fc9c4990f5f66be24873c22d7 \
  --local-dir /models/thinkingmachines/Inkling-2-Mini
../scripts/mem-prep.sh idle && hf download incoai/Inkling-2-Mini-DFlash2 \
  --revision 4f9088ea66c21f2b99ed657d1941c306b03e84d2 \
  --local-dir /models/incoai/Inkling-2-Mini-DFlash2
./pull.sh       # the container (~15 GB compressed), the digest in image.lock
./serve.sh      # DFlash2, foreground, Ctrl-C stops; http://<host>:8888/v1, "inkling-2-mini"
STRATEGY=dspark ./serve.sh    # the cookbook's DSpark recipe, no extra download
```

The default is the DFlash2 draft (last section: 1.35x vLLM's DSpark on code,
1.8x on prose, HumanEval unchanged); the cookbook's two recipes follow.

Stop the SGLang server first (one pool of memory); `serve.sh` refuses
otherwise, and the other servers here refuse while this one runs.

## The recipe

The cookbook's two `dgx-spark` cells
(`docs/src/snippets/configs/thinkingmachines/inkling-2-mini.jsx` in the
SGLang repository), both marked verified, flag for flag:

| | Balanced | DSpark |
|---|---|---|
| Environment | `MAX_JOBS=4` | the same, plus `SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=1`, `SGLANG_OPT_DSV41_DSPARK_MID_FOLD=1`, `SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE=1`, `SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS=1` |
| Parallelism | `--tp 1 --ep 1` | the same |
| Kernels | `--attention-backend fa4 --dtype bfloat16 --page-size 128` | the same |
| Speculative | none | `--speculative-algorithm DSPARK --speculative-num-draft-tokens 8` |
| Memory | `--mem-fraction-static 0.45` | the same |
| The rest | `--grammar-backend xgrammar --enable-multimodal --reasoning-parser inkling --tool-call-parser inkling2` | the same |
| gsm8k (cookbook, 1319 questions, temperature 0) | 93.56% | 93.93% |

Added here: `--served-model-name inkling-2-mini` and `--enable-metrics`
(`../bench/perf.py` reads the accept length from it).

## Knobs

`config.sh`, each overridable from the shell:

| Variable | Default | |
|---|---|---|
| `STRATEGY` | dflash2 | `dflash2` (incoai's draft, patched in), `dspark` or `balanced` (the cookbook's two recipes) |
| `DRAFT_TOKENS` | 8 | `--speculative-num-draft-tokens` with DSpark and DFlash2 |
| `DRAFT_DIR` | /models/incoai/Inkling-2-Mini-DFlash2 | the DFlash2 draft |
| `MEM_FRACTION` | 0.45 | `--mem-fraction-static`; the cookbook's value, see below |
| `MAX_RUNNING`, `CONTEXT_LENGTH` | SGLang's | `--max-running-requests`, `--context-length` |
| `PREFILL_DECODE_INTERVAL` | 1 | `--prefill-decode-interval`: decode rounds between two prefill chunks; 0 = SGLang's (none) |
| `CHUNKED_PREFILL` | SGLang's 8192 | `--chunked-prefill-size` |
| `MULTIMODAL` | 1 | `--enable-multimodal`; 0 = text only |
| `REASONING_EFFORT` | medium | effort for requests naming none (name or 0-0.99; empty = 0.9 as shipped) |
| `PATCH_THINKING` | 1 | the patch that makes `enable_thinking=false` mean effort `none`; 0 = engine as shipped |
| `PROFILE` | 0 | 1 = admin key + trace dir for `../bench/profile_decode.py` |
| `REASONING_PARSER`, `TOOL_CALL_PARSER` | inkling, inkling2 | empty = off |
| `PORT`, `HOST`, `API_KEY` | 8888, 0.0.0.0, none | as for `../serve.sh` |
| `MIN_FREE_GIB` | MEM_FRACTION of the pool + 4 | refuse to start below this MemAvailable |
| `EXTRA_ARGS`, `EXTRA_ENV` | | more `sglang serve` flags; more `NAME=value` for the container, replacing a recipe value of the same name |

## What to watch

- **`MEM_FRACTION=0.45`.** The cookbook's Spark value, and the only one it
  verified there. Measured: 410,240 tokens of KV with ~50 GiB still available. This project runs the 27B at 0.85 and has seen machines wedge above
  that, so 0.6-0.85 is worth measuring rather than assuming.
- **Loop options do not apply to this checkpoint.** The cookbook's
  `--inkling2-loop-num-passes` and `--inkling2-loop-share-cache` need a
  variable-loop checkpoint (`loop_config.is_varloop: true`); revision
  `ed40e7da` has `is_varloop: false` (3 passes fixed), and SGLang refuses
  either flag at startup on it. DSpark refuses a non-default pass count in
  any case.
- **Decode cost.** 5.4B active, but 48 layer visits per token: the cookbook
  says batch-1 decode costs about the same per token as Inkling-2-Small.
  Expect it to be faster than the dense 27B on a Spark (less weight read per
  token), but that is an estimate until `../bench/perf.py` says otherwise.
- **SM12x defaults in the PR.** On SM120-class GPUs the PR forces the FA4
  attention backend, a P2P check and page size 128 when unset ("page size 1
  left 0.5 GB after the KV pool; requests ran out of memory").
- **The image tracks an open PR.** The tag was pushed 2026-11-20 20:16 UTC;
  the PR got commits after that. `image.lock` keeps this build until it is
  moved on purpose (`rm image.lock && EXPECT_PREFIX= ./pull.sh`).
- **Root-owned caches.** The container runs as root, so
  `~/.cache/gb10-sglang-inkling` (JIT and compile caches, kept between runs)
  ends up root-owned. The weights are mounted read-only (`MODEL_RO=0` if the
  loader wants to write beside them).

The vLLM twin, [`../vllm-inkling/`](../vllm-inkling/README.md), serves the
same weights on the same port and model id, for an engine A/B; its README
puts the two recipes side by side.

Measured 2026-11-24 with the recipe as it is: `../vllm-inkling/README.md`,
"Against the SGLang twin" (54.2 tok/s, 420.6 at 48 streams, prefill to 2,887
tok/s, other streams freeze during a long prefill). Boot 6.4 min; KV 410,240
tokens, 48 requests, context 1,048,576. HumanEval not run. Measure like the SGLang profiles, but with the template's own switch: Inkling's
chat template ignores `enable_thinking` (what `../bench/` sends for
"thinking off") and reads only `reasoning_effort` (default 0.9, "high";
`none` still thinks briefly), so

```bash
GB10_TEMPLATE_KWARGS='{"reasoning_effort": "none"}' python3 ../bench/perf.py
```

plus HumanEval and `DRAFT_TOKENS` / `MEM_FRACTION` sweeps. Details and the
vLLM twin's first boot: `../vllm-inkling/README.md`.

## DFlash2 draft (`STRATEGY=dflash2`)

[incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)
@ `4f9088ea`: a separate 5-layer block-diffusion draft (BF16, 0.99 GB, Apache-2.0)
that reads four of the target's layer visits. Its SGLang patch is vendored in
`patches/` at that revision and checked by sha256; on this image it edits 5
SGLang files (`inkling2.py` model and config, `spec_aux_hidden_state.py`,
`dflash.py`, `dflash_worker_v2.py`) and a second run changes nothing. The
draft's card: 3.66 -> 4.80 accepted tokens a step against the bundled DSpark on
HumanEval, 1.27x one stream (H200, temperature 1.0, default effort).

Measured 2026-11-28, one session, one boot each, `../bench/perf.py` at effort
`none`, temperature 0, each recipe as configured (vLLM: GPU_UTIL 0.8, ctx 256K,
DSpark 7; SGLang: mem 0.45, 8 draft tokens):

| | vLLM DSpark | SGLang DSpark | SGLang DFlash2 |
|---|---:|---:|---:|
| Decode, code prompt, 700 tokens | 55.3 tok/s | 59.7 | **74.5** |
| Decode, Russian prose | 21.6 | 21.4 | **39.2** |
| TTFT, short prompt | 193 ms | 218 | 190 |
| Aggregate at 8 / 16 / 32 streams | 154 / 245 / 377 | 158 / 249 / 409 | **231 / 342 / 565** |
| Peak aggregate | 377 (32) | 486 (48) | 565 (32) |
| Prefill 2K / 8K / 32K / 101K | 2,332 / 2,769 / 2,417 / 2,349 | 2,719 / 3,428 / 3,341 / 2,739 | 2,748 / 3,503 / 3,347 / 2,771 |
| One stream during a 32K prefill: longest pause | 2.6 s | 9.7 s | 9.6 s |
| HumanEval, 4096 tokens | 158/164 (2026-11-21) | not run | **159/164** (4 truncated, 1 wrong) |

DFlash2 is 1.35x vLLM's DSpark on code and 1.8x on prose (DSpark drafts prose
badly here: 1.4 tokens a step), 1.5x at 32 streams; HumanEval unchanged, so the
patch does not hurt answers (verification keeps the target's distribution
anyway). What it does not fix: SGLang holds other streams for the whole of a
long prefill (9.6 s against vLLM's 2.6 s). The draft's own accept-length gauge
(`sglang:spec_accept_length`) is a last-batch value, not a run mean; not quoted.

On `OpenUncensored/Inkling-2-Mini-Uncensored` (merged from the LoRA, see
`../vllm-inkling/README.md`): 65.9 tok/s on code, 39.8 on prose, 532 at 32
streams, 678 at 48. The replies differ from the base model's, so the 12% on
code is not a clean acceptance loss; prose and aggregate match the base.

## LoRA

Not in this image, nor in SGLang main on 2026-12-03: Inkling 2's model class
(`models/inkling2.py`) declares no `supported_lora_modules` / `get_hidden_dim`
(Inkling 1's does, for `qkvr` / `wo_ud`), so `--enable-lora` with an attention
adapter stops in `get_hidden_dim` ("not implemented for wo_ud"). Serve adapters
from `../vllm-inkling/` (`LORA=`), or merge them (below in that README).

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

## Prefill scheduling

SGLang runs a long prompt's chunks back to back, so every other stream stops
for the whole prefill. 2026-11-28, DFlash2, uncensored weights, one session,
`../bench/perf.py`:

| | longest pause, 1 stream during a 32K prefill | prefill 32K | aggregate 32 / 48 | decode, code |
|---|---:|---:|---:|---:|
| SGLang as is | 9.77 s | 3,275 tok/s | 527 / 672 | 65.9 |
| `--prefill-decode-interval 1` (default here now) | **2.69 s** | 3,255 | 556 / 669 | 65.7 |
| the same + `--chunked-prefill-size 4096` | **1.40 s** | 3,086 | 519 / 655 | |
| `--enable-mixed-chunk` | 2.61 s | 3,290 | 528 / 658 | 65.8 |

vLLM in the same session: 1.3-2.6 s. `CHUNKED_PREFILL=4096` for interactive
use with long pastes; the interval alone costs nothing measurable.

## Where a decode step goes

`PROFILE=1 ./serve.sh`, then `python3 ../bench/profile_decode.py` (40 steps of
8 tokens, uncensored weights, DFlash2): GPU busy 99%, so no CPU or launch
overhead to win back. MoE experts 55% (NVFP4 layers 0-19 most of it; the
MXFP8 experts of layers 20-23 run FlashInfer's block-scaled MoE GEMM at 685 us
a call, about twice an NVFP4 one), BF16 dense GEMMs 37% (the attention
projections, ~54 MB a layer visit x 48 visits = 2.6 GB a step, and the 926 MB
BF16 `unembed`, ~4.7 ms a step), attention kernels 3%. Both big groups read at
close to the memory's bandwidth, so only fewer bytes help: an FP8 `unembed`
(~-2 ms a step) or FP8 attention projections (~-1.3 GB a step), both a
re-quantized checkpoint this engine must also load; not tried.

## DFlash2 draft tokens: 8, 7, 6

2026-11-28, uncensored weights, `MEM_FRACTION` 0.45, one boot each in one
session, `../bench/perf.py` at effort `none`, temperature 0:

| `DRAFT_TOKENS` | decode, code | accepted a step | decode, Russian prose | accepted a step | aggregate 8 / 32 / 48 |
|---:|---:|---:|---:|---:|---:|
| **8** (default) | 63.6 tok/s | 4.6-5.3 | **39.2** | 2.3-2.5 | **201 / 528 / 630** |
| 7 | **73.5** | 4.6-5.9 | 32.7 | 1.8 | 192 / 513 / 626 |
| 6 | 67.0 | 4.3-5.1 | 32.5 | 1.8 | 195 / 502 / 619 |

7 is ~15% faster on the code prompt (within-run spread ~3%; boot-to-boot ~8%),
but prose drafts much worse below 8 (1.8 tokens a step against 2.4; the draft
is trained on blocks of 8) and the aggregate is slightly lower, so 8 stays.
`DRAFT_TOKENS=7` for one user writing mostly code. The prose replies were
623 / 631 / 641 tokens long, so that row is close to, not exactly,
like-for-like.

Not measured yet: `MEM_FRACTION` 0.7 and decode with 4 / 8 / 12 sessions of
64K each resident (`../bench/longctx.py --ctx 64000 --decode-window 60
--streams 4 8 12` measures exactly that).
