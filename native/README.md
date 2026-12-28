# Qwen3.8-27B on DGX Spark (GB10)

A measured recipe for the fastest Qwen3.8-27B setup I could get on a DGX Spark:
**stock SGLang + DFlash2 speculative decoding**, installed natively with pip
(no Docker) and run as a systemd service.
Other models plug in as profiles: [Gemma 4 31B](#gemma-4-31b) and
[Qwen3.8-Flash-Next](#qwen38-flash-next) so far.

Throughput measured at the max-aggregate configuration (draft 10, 32
concurrent requests: the `qwen3.8-27b-throughput` profile); HumanEval does
not depend on it:

| Target | Single-stream | Peak aggregate | TTFT | HumanEval, thinking off |
|---|---:|---:|---:|---:|
| `RadixArk/Qwen3.8-27B-NVFP4` (default) | **70.1 tok/s** | **572 tok/s** @ 32 | 197 ms | 93.9% |
| `Qwen/Qwen3.8-27B-FP8` | 49.5–51.3 tok/s | 494–514 tok/s @ 32 | 273–293 ms | **97.6%** |

Tuned for one stream (draft 16), NVFP4 reaches **78.6 tok/s**, and 97.0% on
HumanEval with thinking on. **Pick by what you need:** FP8 is Qwen's own
checkpoint and the more accurate one with thinking off, NVFP4 is ~40% faster
on single-stream and 2.5× faster on prefill. With thinking on (medium effort)
both make at most one HumanEval error, so there the faster one wins
([Quality](#quality)). NVFP4 is the default target (since 2026-10-17);
`MODEL_DIR=/models/Qwen3.8-27B-FP8` serves FP8. On single-stream alone both are 1.5–2.5× the
widely-shared "FP8 on vLLM at ~32 tok/s" recipe.

**These numbers come from the earlier Docker build** (a patched SGLang
image), before SGLang shipped DFlash2 support upstream. The native install
below runs the same flags on stock SGLang 0.5.20 and has not been
benchmarked yet. Full data in [`results/RESULTS.md`](results/RESULTS.md);
the build behind it in [`results/BUILD-MANIFEST.md`](results/BUILD-MANIFEST.md).

Most of what this repo contributes is **which flags, at which values, and
why**: the GDN pool that actually bounds concurrency, the draft-token count
whose optimum depends on the workload, the memory fraction that doesn't
matter for speed but does for stability. Plus a benchmark suite that refuses
to report numbers it can't trust.

**A step-by-step manual for every model here (in Russian):
[`MANUAL.md`](MANUAL.md).**

## Quick start

```bash
git clone https://github.com/reproart/gb10-repo-modified.git
cd gb10-repo-modified/native      # this directory is the whole project

# System packages: venv support, plus the headers and C compiler Triton needs at boot
sudo apt install python3.12-venv python3.12-dev build-essential
sudo mkdir -p /models && sudo chown $USER /models

./serve.sh install     # venv with stock SGLang 0.5.21 + the hf CLI, no Docker (~10 GB)

# The weights (one-time, ~35 GB), at the revisions the results were measured on:
HF=~/spark/venv/bin/hf
$HF download RadixArk/Qwen3.8-27B-NVFP4 --revision 554ebba9b5f1b79dc11246341960360e6ef05ef4 \
  --local-dir /models/RadixArk/Qwen3.8-27B-NVFP4
$HF download z-lab/Qwen3.8-27B-DFlash2 --revision 50307d4c4cde6860d4eee73e2547cd786fe8e8a4 \
  --local-dir /models/Qwen3.8-27B-DFlash2
# option: Qwen's FP8 target instead (more accurate with thinking off, ~40% slower;
# see the table above; then MODEL_DIR=/models/Qwen3.8-27B-FP8):
#   $HF download Qwen/Qwen3.8-27B-FP8 --revision 017b9c7af6b5689d5dd426a76e0bc077eb5ca20a \
#     --local-dir /models/Qwen3.8-27B-FP8
# (already in an HF cache? skip this, see "Weights" below)

# Point MODEL_DIR / DRAFT_DIR in models/qwen3.8-27b.sh at those dirs, then:
./serve.sh                           # boots on :8888; ready when /v1/models answers
python3 bench/perf.py --only warmup  # optional: compile first-use kernels now
```

All model repos are public; no token needed.

Built for Ubuntu 24.04 (DGX OS), kernel 6.17-nvidia, driver 580.x / CUDA 13.0,
128 GB unified, Python 3.12. No Docker anywhere.

---

## 1. Check the host

```bash
./scripts/00-check-host.sh
```

Driver and CUDA version, Python 3.12 with `venv`, free memory, and whether
earlyoom is running. Run it again after `./serve.sh install`: it then also
checks that the venv's torch sees the GPU.

## 2. Install SGLang

```bash
./serve.sh install
```

Creates `~/spark/venv-sglang-0.5.21` (`GB10_WORKDIR` in `serve.sh`,
`SGLANG_VERSION` in the model profile), installs SGLang into it, and points `~/spark/venv` at it. The
venv carries the `hf` CLI too.

It installs the exact versions in `requirements/sglang-<version>-aarch64-py312.txt`
(a version without one yet, as 0.5.21 until its lock is committed, is
resolved on install and its lock written there), as
[`requirements/sglang-0.5.20-aarch64-py312.txt`](requirements/sglang-0.5.20-aarch64-py312.txt):
all 206 packages have prebuilt aarch64 wheels, so nothing compiles at install
time. (At first boot Triton compiles small C launchers, which is what
`python3.12-dev` and `build-essential` are for; install checks they are
there.) The lock
holds the pip-installed CUDA compiler at 13.0 to match the driver
([`constraints-cuda130.txt`](requirements/constraints-cuda130.txt)); left
alone, one dependency pulls nvcc 13.4.

### Trying a newer SGLang

```bash
# in models/qwen3.8-27b.sh: SGLANG_VERSION="${SGLANG_VERSION:-0.5.21}"
./serve.sh install     # new venv next to the old one, plus a new lock
./serve.sh             # the startup lines name the version and venv in use
```

- **Each version has its own venv**, `~/spark/venv-sglang-<version>`, so
  the one that works stays untouched. Rolling back is setting
  `SGLANG_VERSION` back; its venv is still there. Delete the ones you're done
  with (~8 GB each).
- **Each version has its own lock.** With none in `requirements/` for this
  version, machine and Python, `install` resolves `sglang==<version>` with the
  same CUDA 13.0 hold and writes one, e.g.
  `requirements/sglang-0.5.21-aarch64-py312.txt`. Commit it once that version
  has served and benchmarked well; delete it to re-resolve. A version that
  doesn't resolve leaves nothing behind.
- **Nightly builds:** `SGLANG_INDEX=https://docs.sglang.ai/whl/cu130/` and
  the exact nightly version string.
- **What can break:** the server flags in
  [`scripts/serve-sglang.sh`](scripts/serve-sglang.sh) were checked against
  0.5.20. A newer version that renames one fails at boot with
  `unrecognized arguments`. One that needs a newer CUDA than the 13.0 hold
  fails to resolve: with a newer driver, empty `SGLANG_CONSTRAINTS` lifts it.
  And no throughput or quality number here has been measured on it: run
  `bench/perf.py` before trusting it.

It also tries to install `flashinfer-cubin` (precompiled kernels, as the
official image has) from FlashInfer's own index. If that fails, it says so,
and FlashInfer compiles those kernels on the first boot instead.

## 3. Weights

The server loads two local directories, `MODEL_DIR` and `DRAFT_DIR` in the
model profile (`models/qwen3.8-27b.sh`), and never touches the Hub (`HF_OFFLINE=1`). Two ways to fill them:

- **Download once** with `hf download --revision <sha> --local-dir <dir>`, as
  in the quick start. Always pass `--revision`: without it you get the repo's
  mutable default, which is not necessarily what was measured here.
- **Reuse an HF cache** you already have, without copying: point the variable
  at the snapshot directory, whose name is the revision.

  ```bash
  ls -d ~/.cache/huggingface/hub/models--*/snapshots/*
  # the old Docker toolkit kept its own cache:
  ls -d ~/spark/Qwen3.8-27B-SGLang-DGX-Spark/.cache/huggingface/hub/models--*/snapshots/*
  ```

| Checkpoint | Revision | Size |
|---|---|---:|
| `RadixArk/Qwen3.8-27B-NVFP4` (default target) | `554ebba9b5f1b79dc11246341960360e6ef05ef4` | ~22 GB |
| `Qwen/Qwen3.8-27B-FP8` | `017b9c7af6b5689d5dd426a76e0bc077eb5ca20a` | ~29 GB |
| `z-lab/Qwen3.8-27B-DFlash2` (draft) | `50307d4c4cde6860d4eee73e2547cd786fe8e8a4` | ~3 GB |
| `RadixArk/DaisyRose-27B-NVFP4` (`daisyrose-27b`) | `c4d85c5dfad123426555c22f4e24bb15381f0bdb` | ~22 GB |

At startup the server prints each directory with the revision it holds (the
snapshot name, or the metadata `hf download --local-dir` leaves in
`<dir>/.cache/huggingface/`), because the boot log itself doesn't say.

## 4. Configure: `serve.sh` and a model profile

Two kinds of files, each knob with why it has the value it has. Keep your
settings as a local-only commit on top of them.

- [`serve.sh`](serve.sh) in the repo root: **the machine**, and which profile
  to serve by default.
- [`models/<profile>.sh`](models/): **one model**: its weights, the SGLang
  version it runs on, and its own flags (a `model_args` function). The one
  this README is about is [`models/qwen3.8-27b.sh`](models/qwen3.8-27b.sh);
  see [Other models](#other-models-profiles) for the rest.

| Knob | Where | Default | |
|---|---|---|---|
| `PROFILE` | `serve.sh` | `qwen3.8-27b` | served when `./serve.sh` names none |
| `JIT_JOBS` | `serve.sh` | `2` | parallel compiles for kernels built on first boot; see the traps |
| `API_KEY` | `serve.sh` | none | `"$(cat ~/.qwen-api-key)"` keeps the secret out of git |
| `HF_OFFLINE` | `serve.sh` | `1` | no Hub access while serving |
| `CPUSET` | `serve.sh` | `5-9,15-19` | the Cortex-X5 cores; empty disables pinning |
| `PORT`, `HOST` | `serve.sh` | `8888`, `0.0.0.0` | |
| `SERVED_ALIASES` | `serve.sh` | `qwen` | more model ids for every SGLang profile, after its own name in `/v1/models` (`patches/gb10_served_aliases.py`): a client set up with `qwen` keeps its settings whichever profile serves; empty = the profile's name only |
| `MODEL_DIR`, `DRAFT_DIR` | profile | `/models/RadixArk/Qwen3.8-27B-NVFP4`, `/models/Qwen3.8-27B-DFlash2` | step 3 |
| `SGLANG_VERSION` | profile | `0.5.21` | `0.5.20` goes back; see "Trying a newer SGLang" |
| `DRAFT_TOKENS` | profile | `15` | 11 if you mostly run 10-12 requests at once, 10 for cap 32 (step 8) |
| `MAX_RUNNING` | profile | `16` | the most requests you run at once; sizes the GDN pool and CUDA graphs with it (step 7) |
| `MEM_FRACTION` | profile | `0.80`; `0.85` with `scripts/host-tuning.sh` applied | see the earlyoom trap |
| `CHUNKED_PREFILL`, `PREFILL_DECODE_INTERVAL` | profile | `2048`, `1` | one decode round after each prefill chunk: streams already generating pause ~1-2 s instead of the whole long prompt (`perf.py --only interference`); 8192 / 0 before 2026-10-17 |
| `PREFILL_CUDA_GRAPH` | profile | `0` | 1 turns prefill CUDA graphs on (untested here) |
| `CONTEXT_LENGTH` | profile | `262144` | |
| `SPEC` | profile | `dflash` | `mtp`: the checkpoint's own MTP head (NEXTN 3/1/4, `MTP_STEPS`, `MTP_DRAFT_TOKENS`) instead of DFlash2; unmeasured here |
| `FP8_DRAFT` | profile | `1` (`-dspark`: `0`) | the DFlash2 draft's MLPs and o_proj in FP8 weight-only (Marlin): +4% single-stream, accept_len unchanged |
| `FP8_GEMM_TUNE` | profile | `exact` | the FP8 GEMMs' kernels: tuned at the verify sizes themselves (15, 30, ..., 240 rows; `patches/gb10_fp8_tune.py`) instead of FlashInfer's 16, 32, ..., 256, where a tactic could land on a slow kernel at 15 rows (the slow single-stream boots, 88-89.5 against 93.8-94.2 tok/s); `heuristic` = cuBLASLt's own pick, `stock` = as SGLang ships |
| `FP4_GEMM_BACKEND` | profile | auto | dense NVFP4 GEMM kernel (`marlin`, `flashinfer_cudnn`, `flashinfer_trtllm`, ...); cudnn: no gain; marlin +2% single-stream, -23% at 12 streams |
| `FP8_SIDE` | profile | `0` | 1: the target's BF16 linear layers to FP8 (Marlin); on RadixArk's NVFP4 only GDN's small in_proj_ba (~2% of a step) |
| `EXTRA_ARGS` | profile | | any SGLang flags, appended last so they win |

Profile values are `${VAR:-default}`, so a one-off experiment needs no edit:
`DRAFT_TOKENS=16 MAX_RUNNING=16 ./serve.sh`. The machine settings in
`serve.sh` are exported as they stand, and win over the shell.

## 5. Serve

```bash
./serve.sh
```

Serves on **:8888**, OpenAI- and Anthropic-compatible, model name
`qwen3.8-27b-sglang`. Ready when `curl -s localhost:8888/v1/models` answers.
The first boot compiles kernels and can take much longer than later ones
(see Traps); they are cached under `~/.cache/flashinfer` and `~/.triton`.

It prints the profile, the checkpoint directories with their revisions and
the caps, then `exec`s `python -m sglang.launch_server`. The flags every model
gets are in [`scripts/serve-sglang.sh`](scripts/serve-sglang.sh); the model's
own in its profile's `model_args`.

Benchmark it:

```bash
python3 bench/perf.py      # defaults to http://127.0.0.1:8888/v1
```

## 6. Run it as a service

```bash
./scripts/install-service.sh               # the default profile; asks for sudo
./scripts/install-service.sh gemma4-31b    # or another one
journalctl -u gb10-sglang -f               # watch the boot
```

Installs `gb10-sglang.service`, running `./serve.sh <profile>` as you from
this checkout, enabled at boot. After editing `serve.sh` or the profile:
`sudo systemctl restart gb10-sglang`. It is one unit for one model: running
the installer with another profile switches it.

- Restarts on failure, but gives up after 3 failed starts in 20 minutes, so a
  config that can't boot doesn't loop.
- `MemoryMax=110G` (`SERVICE_MEMORY_MAX` to change) is the cgroup limit
  `docker --memory` used to provide. Whether GPU-side allocations on GB10's
  unified memory count toward it has not been tested here.
- Logs go to the journal, which rotates them. The Docker setup needed a
  daemon-wide log cap for that; this doesn't.

### Host memory settings (optional, measured as an A/B)

```bash
./scripts/host-tuning.sh --check   # the live values against these; changes nothing (no sudo)
./scripts/host-tuning.sh           # apply (sudo); again gives the same result
./scripts/host-tuning.sh --undo    # put back what was there before the first apply
```

Then restart the server. It applies, on this one Spark, what the two-Spark
DeepSeek recipe found against prefill stalls (`tensorfold-dsv41/runs/2026-10-18`:
slow prompt chunks 46 of 248 with background compaction on, 2 with these):

| | Before (default) | After |
|---|---|---|
| `vm.swappiness` | 60 | 10 |
| `vm.compaction_proactiveness` (background compaction) | 20 | 0 |
| `vm.extfrag_threshold` | 500 | 500 |
| `vm.min_free_kbytes` | set at boot | 1 GiB |
| `vm.watermark_scale_factor` | 10 | 50 |
| earlyoom | ~8 GB, kills the largest process | 1 / 0.5 GiB (SIGTERM / SIGKILL), the server first (`sglang::scheduler`, python, tensorfold, llama-server, vLLM), never sshd, systemd, dockerd or the display stack |
| swap for SGLang | allowed | off |
| `MEM_FRACTION`, 27B profiles | 0.80 | 0.85 |

The sysctls go to `/etc/sysctl.d/99-gb10.conf`, the values from before to
`/var/lib/gb10-host-tuning/`, earlyoom's file keeps its old self as
`.pre-gb10`. Swap: once applied, `./serve.sh` runs SGLang in a user scope
with `MemorySwapMax=0` (`NOSWAP`, `auto`), after checking the limit really
takes on this machine (else it warns); the boot prints a `memory` line; the
service unit has that limit already; `NOSWAP=0` runs as before. A failed
apply rolls the machine back; `scripts/test-host-tuning.sh` runs the root
part against stub `sysctl` / `systemctl` (16 checks); `scripts/00-check-host.sh`
says whether it is applied. `perf.py`'s prefill rows now print
the kernel's direct compaction and reclaim stalls and swap-outs during each
prompt (`/proc/vmstat`, local server only). Measured on the 27B, three full
runs without and three with (results/RESULTS.md, "Host tuning"): **no change
in prefill**, because SGLang takes its pool at start and the kernel never
stalled without the tuning either (0 stalls in every row both ways). What
it does give: earlyoom at 1 GiB, so the 27B profiles default to
`MEM_FRACTION=0.85` when it is applied (~1.15M tokens of KV, four 262K
sessions), and a server that cannot swap. Flash-Next's n-gram table, read
through mmap, is where it could still matter; not measured.

### Memory before each start, and no large copies beside a server

```bash
./scripts/mem-prep.sh sudoers [worker]   # once: lets the two writes below run without a password (here and on a worker)
./scripts/mem-prep.sh status [worker]    # free memory, the part of it in blocks of 2 MiB or more, uptime
./scripts/mem-prep.sh idle [worker]      # exit 1, saying what, while anything runs on a GPU
./scripts/mem-watch.sh [seconds] [count] # a line a minute: available, page cache, dirty, anon, swap, GPU-held, top 5 by RSS
```

`mem-watch.sh` is for the case earlyoom leaves open: it logs how little was
left when it acted, not who took it. Run it beside a server (`nohup
scripts/mem-watch.sh >/dev/null 2>&1 &`, log in `~/.cache/gb10/mem-watch.log`):
the line where `avail` falls says which kind of memory grew (`anon`: some
process's heap; `dirty`: a write; `cache`; `other`: what the GPU driver holds,
a model server's CUDA allocations, in nobody's RSS) and the process list who.
2026-11-02 on a GX10, a vLLM server idle for 88 minutes after a long-context
run lost its engine to earlyoom with 1015 MiB available and 6 GiB of swap in
use; nothing else was running that anyone knew of.

Every server here (`./serve.sh`, `vllm-b12x/`, `sglang-inkling/`, `sglang-inkling-diffbot/`, `vllm-inkling/`, `vllm-ling/`, `vllm-ernie/`, `vllm-flash-ar/`, `vllm-nemochonk/`, `vllm-nemochonk-sojufx/`, `vllm-muse-glimmer/`, `vllm-muse-diffbot/`, `tensorfold-dsv41/`,
`vllm-dsv41/`, `tensorfold-glm53/`, `llamacpp/`) now runs `mem-prep.sh prep`
before it starts, on both nodes for the pairs: with the GPU idle, it drops
the page cache and compacts free memory, and prints a line with how much is
free and how much of that is in blocks of 2 MiB or more (`MEM_PREP=0` skips
it). From sudoingX's DeepSeek recipe (`dgx-spark-deepseek-v41`, FINDINGS 1,
22, 24; their measurements): CUDA allocations on GB10 do not reclaim the page
cache (a 67 MB one failed with 45 GB "available"); after days of uptime free
memory splits into small blocks and a GPU job ran ~2x slower than on its
twin; over 16 boots of one server the decode rounds were faster the more
free 2 MiB+ blocks there were at boot. The drop and compaction take under a
second with the GPU idle. That is one candidate for this project's ~8%
boot-to-boot spread ("Boot-to-boot variance" in results/RESULTS.md); `perf.py`
now prints the free memory, the 2 MiB+ part and the uptime in its header,
and what `mem-prep.sh` logged at the server's start, so runs can be compared
on it. It is a one-off before a start: `vm.compaction_proactiveness=0`
(background compaction while serving) stays.

The downloads, image pulls and copies (`tensorfold-dsv41/download.sh` and
`build.sh`, `vllm-dsv41/pull.sh`, `vllm-b12x/pull.sh`, `sglang-inkling/pull.sh`, `sglang-gigachat4/pull.sh`, `sglang-qwen4/pull.sh`, `vllm-inkling/pull.sh`, `vllm-ling/pull.sh`, `vllm-nemochonk/setup.sh`, `vllm-muse-glimmer/pull.sh` and `fetch.sh`, `vllm-ernie/build.sh`,
`vllm-flash-ar/build.sh`, `download.sh` and `prepare.sh`,
`tensorfold-glm53/setup.sh`, `./serve.sh install`, `llamacpp/build.sh`)
refuse while anything runs on a GPU of a node they touch: their Spark
stopped answering (no ssh, no ping) during a 25 GB copy beside a GPU job.
`ALLOW_BUSY_GPU=1` goes on anyway. `hf download` by hand is the same risk:
stop the server first. `scripts/test-mem-prep.sh` runs it against stubs
(17 checks).

## 7. Concurrency: three flags, one knob

Concurrency on this hybrid (Gated DeltaNet) model is bought with **GDN state,
not KV cache**, and three flags co-limit it. Raising only the obvious one
measures nothing:

| Flag | Set to |
|---|---|
| `--max-running-requests` | `MAX_RUNNING` |
| `--max-mamba-cache-size` | `5 × MAX_RUNNING` (5 state slots per request: 4, plus 1 for the DFlash2 verify) |
| `--cuda-graph-max-bs-decode` | `MAX_RUNNING` (else larger batches fall back to eager) |

SGLang clamps `max_running_requests = max_mamba_cache_size / 5` and logs it.
Check the `max_running_requests` line after a change.

Measured on NVFP4, draft 8, short prompts:

| Streams | cap 4 | cap 16 |
|---:|---:|---:|
| 1 | 58.3 | 52.9 |
| 8 | 190.1 | 315.9 |
| **16** | — | **480.7** |
| 32 | — | 469.8 |

The peak tracks the cap, not the hardware: cap 32 (pool 160) moves NVFP4 to
**572 tok/s** at 32 streams with sub-second TTFT, i.e. nothing queued. Cap 48
(pool 240, ~47 GB of GDN state) does not fit alongside a usable KV pool on
128 GB and failed to boot here; treat 32 as the practical ceiling.

Aggregate is bought with memory, and these are short-prompt figures. Each
GDN slot costs 0.196 GB at `--mamba-ssm-dtype bfloat16` (twice that at the
float32 default), so pool 160 is ~31 GB taken from the KV pool.
[An independent run](results/REPRODUCTION.md) measured higher still at pool
160 (606.4) and 240 (640.9); we could not reproduce those magnitudes, see that
file for why.

For a single interactive user, `MAX_RUNNING=4` gives the memory back to KV at
~5% better single-stream.

### Which cap: set it to the load you actually have

The cap reserves GDN state up front, used or not, and does nothing for speed
below it. So the default profile uses **cap 16** (12 before 2026-10-17): ~25
GiB of GDN state and verify buffer at draft 15 instead of cap 32's ~35 at
draft 10, with the difference in the KV pool (~995K fp8 tokens at 0.80).

| Profile | For | Cap / draft | What it gives |
|---|---|---|---|
| `qwen3.8-27b` (default) | up to ~16 concurrent requests | 16 / 15 | ~995K tokens of KV at 0.80 (three 262K sessions); 88-94 tok/s single-stream, 321-330 at 8, 410-436 at 16 (RadixArk NVFP4, FP8 draft, SGLang 0.5.21) |
| `qwen3.8-27b-single` | 1–2 users | 16 / 16 | 70.9 tok/s single-stream (Uncensored finetune) |
| `qwen3.8-27b-longctx` | six 262K sessions | 6 / 10, 0.85 | see below |
| `qwen3.8-27b-throughput` | many short requests | 32 / 10 | 597.8 tok/s peak (RadixArk NVFP4) |
| `qwen3.8-27b-dspark` | A/B against DFlash2 | 12 / DSpark gamma 7 (verify 8) | RadixArk's DSpark draft instead of DFlash2; unmeasured here |
| `zen6` | 1M-token context | 12 / 15 | zenlm/zen6: RadixArk's NVFP4 with YaRN x4 in its config and the DFlash2 draft in `dflash2/`; context from the checkpoint's YaRN; 80.0 tok/s single-stream, 408 at 12 (draft 11), as RadixArk |
| `daisyrose-27b` | RadixArk's RL finetune | 16 / 15 | RadixArk/DaisyRose-27B-NVFP4: Qwen3.8-27B after RL only, in RadixArk's NVFP4 layout; everything from the base profile, DFlash2 by default, `SPEC=dspark` for the draft the card recommends; 90.6 tok/s single-stream, 430 at 16 (DSpark: ~50 single-stream) |
| `meerkat-triz` | TRIZ fine-tune | 12 / 15 | Meerkat-AI's LoRA merged into Qwen/Qwen3.8-27B with `scripts/merge-lora.py`, then block FP8 like Qwen's own with `scripts/fp8-like-reference.py` (or FP8 at load); compare answers with `bench/answers.py`; unmeasured |

### Long sessions: how many 262K contexts fit

The other end of the trade: a few requests, each with the full 262K context.
From the native boot logs:

| Per token of context | Per GDN slot | Pools get |
|---|---|---|
| 42 KiB of KV: 32 target + 10 draft (fp8) | ~0.0735 GiB; the cap reserves `MAMBA_CACHE` slots (6 per request) plus `MAX_RUNNING` × `DRAFT_TOKENS` in the verify buffer | free at start − weights − (1 − `MEM_FRACTION`) × 121.6 GiB |

So one 262K session is 10.5 GiB of KV, and the cap's state comes off the top
whether or not it is used. Anchored on the default profile's boot at 0.85
(cap 16, draft 15, pool 96, RadixArk NVFP4, 2026-10-17): `KV Cache is
allocated ... #tokens: 1146098`, 35.0 GiB target + 10.9 GiB draft, next to
7.1 GiB of GDN slots and 17.6 GiB of verify buffer, ~70.6 GiB of pools. Each
0.05 of `MEM_FRACTION` moves the pools by ~6.1 GiB:

| `MEM_FRACTION` | Pools | KV, default profile | 262K sessions: default (cap 16, draft 15) | `-longctx` (cap 6, draft 10) | `-longctx`, draft 15 |
|---:|---:|---:|---:|---:|---:|
| **0.80** (default without host tuning) | 64.5 GiB | 39.8 GiB, ~995K tokens | **3** (3.8) | 5 (5.5) | 5 (5.3) |
| **0.85** (default with `scripts/host-tuning.sh`) | 70.6 GiB | 45.9 GiB, 1,146,098 (boot log) | **4** (4.4) | **6** (6.05, on the edge) | 5 (5.8) |
| 0.90 | 76.7 GiB | 52.0 GiB, ~1.30M | 4 (4.95) | 6 (6.6) | 6 (6.4) |

The default profile holds three full-length sessions, or its ~995K tokens
spread over more requests (16 of ~62K each). Six is the ceiling of any
profile; a seventh would need ~0.94. The lever is `MAX_RUNNING` (with
`DRAFT_TOKENS`) more than `MEM_FRACTION`: the default's cap 16 at draft 15
reserves ~25 GiB, the throughput profile's cap 32 ~35, six requests at draft
10 ~7. `./serve.sh qwen3.8-27b-longctx` is that setting (cap 6, draft 10, a
GDN slot per session to keep its state cached between turns, 0.85; the rest,
SGLang 0.5.21 and chunk 2048 with a decode round between chunks, from the
default). Untested as a whole; check it:

```bash
./serve.sh qwen3.8-27b-longctx      # boot log: "KV Cache is allocated ... #tokens: N"; N / 262144 = sessions
python3 bench/longctx.py --ctx 250000 --streams 2 4 6 --gen 1000   # holds each KV resident; ~40 min
```

At 0.85 watch earlyoom (`journalctl -u earlyoom`): if it kills the scheduler
(exit code -15) during a long prefill, lower its `-m` threshold
(`systemctl cat earlyoom`) or use `MEM_FRACTION=0.82`. And budget time as well
as memory: prefill runs one sequence at a time at ~1,300 tok/s (101K, chunk
2048; lower further out), so filling a 262K context takes ~3.5-4 minutes, six
of them over 20. With the decode round between chunks the other sessions keep
generating meanwhile (slowly) instead of stopping for those minutes.

## 8. Tune draft tokens: the largest single-stream lever

`--speculative-num-draft-tokens` (`DRAFT_TOKENS`). Measured on NVFP4:

| draft | single | agg @16 | accept_len | accept_rate |
|---:|---:|---:|---:|---:|
| 6 | 49.5 | 404.2 | 5.25 | 0.85 |
| 8 (draft's block size) | 61.3 | 429.2 | 6.63 | 0.80 |
| 10 | 65.2 | **435.1** | 7.18 | 0.69 |
| 12 | 75.1 | 402.8 | 8.27 | 0.66 |
| 16 | **78.6** | 384.8 | 9.52 | 0.57 |
| 20 | 72.0 | 330.7 | 8.48 | 0.40 |
| 24 | 69.0 | 284.5 | 8.40 | 0.32 |

**The optima diverge, so pick one:** 16 for interactive/single-stream (+28%
over 8; a second machine measured +41.6%), 10 for concurrent serving at cap
32 (the throughput profile). You cannot have both.

**At cap 12, then the default, 11 is the middle that wins most.** Three runs each
on `nvidia/Qwen3.8-27B-NVFP4`, aggregate tok/s
([RESULTS](results/RESULTS.md#draft-10--11--12-at-cap-12-2026-092526)):

| Draft | single-stream | 2 streams | 4 | 8 | 12 |
|---:|---:|---:|---:|---:|---:|
| 10 | 69.8 | 112 | **186** | 259 | **404** |
| **11** (default) | 73.6 | 124 | 169 | **319** | 401 |
| 12 | **74.1** | **125** | 163 | 311 | 392 |

The dip at 4 streams reproduces at 11 and 12 and is not CUDA-graph padding
(every batch size up to 8 is captured); the verify batch then has 44-48 rows
instead of 40, so likely a kernel shape. If your load sits at 3-5 streams,
`DRAFT_TOKENS=10`.

**Another draft: DSpark.** `qwen3.8-27b-dspark` swaps DFlash2 for
[RadixArk/Qwen3.8-27B-DSpark](https://huggingface.co/RadixArk/Qwen3.8-27B-DSpark)
(1.86B, `--speculative-algorithm DSPARK`, in SGLang 0.5.20) with everything
else from the base profile, so `bench/perf.py` against each is a
like-for-like comparison. It verifies 8 tokens per step (gamma 7, the card's
value; `DSPARK_GAMMA` to sweep), against DFlash2's 11, so its verify buffer
is smaller. Download and details in the profile.

On the native build, with the Uncensored NVFP4 finetune: **56.4 → 70.9
tok/s** single-stream going from 10 / 32 to 16 / 16, peak aggregate 558 → 375
([RESULTS](results/RESULTS.md#draft-16--cap-16-on-the-native-build)). The
`qwen3.8-27b-single` profile is that setting: `./serve.sh qwen3.8-27b-single`.

Where the two cross, from two native runs of the Uncensored finetune
(aggregate tok/s, 300-token answers):

| Streams | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| draft 10 (cap 32) | 55.4 | 100.5 | **186.8** | **288.5** | **439.6** |
| draft 16 (cap 16) | **62.2** | **115.5** | 179.1 | 254.2 | 375.4 |

**Around 3 concurrent streams.** Below it draft 16 wins, above it draft 10.

Move `MAX_RUNNING` with it. The DFlash2 verify buffer
(`intermediate_ssm_state_cache` in the boot log) costs ~70 MB per running
request per draft token: 23.2 GB at 32 x 10 on the native build, ~37 GB at
32 x 16, which the KV pool pays for. Single-stream is
`DRAFT_TOKENS=16 MAX_RUNNING=16 ./serve.sh` (~18 GB).

Past 16, `accept_len` *falls* even though more tokens are drafted: the
drafter can't sustain longer correct runs, so you pay draft compute for tokens
that get rejected. Quality is unaffected at any value, since every draft token
is verified against the target.

## Quality

HumanEval, 164 problems at temperature 0, each executed against its real unit
tests (real pass@1, not self-judged). Measured with the Docker build; the
harness, which sandboxes the generated code in a container, is not part of
this Docker-free project. Details in [`results/RESULTS.md`](results/RESULTS.md#quality--humaneval).

| Target | Thinking off | Thinking on | Tokens/problem (off / on) |
|---|---:|---:|---:|
| FP8 | **97.6%** | 157/157 answered correctly, 7 ran out of budget | ~200 / ~1,569 |
| NVFP4 | 93.9% | **97.0%** | ~200 / ~945 |
| NVFP4, **native build** | 95.1% | **98.8%** (`reasoning_effort` medium) | ~206 / ~737 |

The native build scores within the ±2-problem noise of the Docker build
([RESULTS](results/RESULTS.md#humaneval-on-the-native-build)); `medium`
thinking effort beat `xhigh` there with fewer tokens and fewer runaways.

FP8 with thinking off already matches NVFP4 with thinking on.

**With thinking on, the quantization gap closes.** At `reasoning_effort`
medium every target run here, FP8 and the NVFP4 exports alike, made at most
one error on HumanEval; with thinking off they make 7-9. Thinking makes up
for what the 4-bit weights lose on this set, so for thinking workloads the
faster checkpoint costs nothing measurable here. Two limits: HumanEval is at
its ceiling there, so it cannot rank the targets any more (a harder set
could), and thinking costs tokens (~737 per problem against ~206), which the
speed of the NVFP4 target pays back.

---

## Other models: profiles

A profile is one file in [`models/`](models/): where the model's weights
are, the SGLang version it runs on, and a `model_args` function with the
flags only that model takes. Everything else (checks, environment, the flags
all models share, the service, the manifest) is common.

```bash
ls models/                        # daisyrose-27b  gemma4-31b  ling-3.0-flash(-vl)  meerkat-triz  mimo-v2.6-flash  ornith-1.5-35b  qwen3.8-27b(-single,-longctx,-throughput,-dspark,-ablated)  qwen3.8-flash-next(-abliterated,-ablated)  qwen4-35b  zen6
./serve.sh gemma4-31b             # serve it
./serve.sh gemma4-31b install     # its SGLang version, if it differs
./serve.sh gemma4-31b manifest
```

One model at a time: a second server on the same port refuses to start, and
the service runs one profile. Profiles on the same SGLang version share a
venv. To add a model, copy the profile closest to it and change the weights,
`SERVED_MODEL_NAME` and `model_args`.

### DaisyRose-27B

[`models/daisyrose-27b.sh`](models/daisyrose-27b.sh): RadixArk/DaisyRose-27B-NVFP4,
Qwen3.8-27B trained further by reinforcement learning only (RadixArk's card:
Terminal Bench 4.1 5.6 -> 12.0, small gains elsewhere), a drop-in for the base.
Read against RadixArk/Qwen3.8-27B-NVFP4 file by file: the same tensors and
NVFP4 / FP8 layout, byte-identical tokenizer, chat template and sampling
defaults; its config.json, written by a newer transformers, parses on SGLang
0.5.21. So the profile takes everything from `qwen3.8-27b.sh` and changes the
weights and the served name (`daisyrose-27b`, and the `qwen` alias as every
profile). Both drafts were trained on the base model, not on this one:
DFlash2 is the default, `SPEC=dspark ./serve.sh daisyrose-27b` takes RadixArk's
DSpark, which the card recommends. On the GX10: **90.6 tok/s** single-stream
with DFlash2 against 93.8 for the base, 343 / 430 tok/s at 8 / 16 streams (the
base 322 / 430), prefill the same; DSpark ~50 tok/s single-stream
([RESULTS](results/RESULTS.md)).

### Gemma 4 31B

[`models/gemma4-31b.sh`](models/gemma4-31b.sh), from the SGLang cookbook's
Gemma 4 recipe: BF16 weights, the paired `-assistant` model for MTP (NEXTN,
5 steps, 6 draft tokens), the `gemma4` reasoning and tool-call parsers.

```bash
HF=~/spark/venv/bin/hf
$HF download google/gemma-4-31B-it --local-dir /models/gemma-4-31B-it
$HF download google/gemma-4-31B-it-assistant --local-dir /models/gemma-4-31B-it-assistant
./serve.sh gemma4-31b             # serves as "gemma-4-31b" on :8888
```

- **Not measured on GB10.** The cookbook has no DGX Spark cell for Gemma 4, so
  every value in the profile is a starting point. Run `bench/perf.py` (and
  `MTP=0 ./serve.sh gemma4-31b` for the baseline) before trusting it.
- **Expect it to be slow.** 31B in BF16 is ~62 GB of weights, and decode on
  GB10 is bound by memory bandwidth (~273 GB/s): roughly 4 tok/s per stream
  before speculative decoding, which is why MTP is on. The QAT release keeps
  BF16 weights, so it is no faster to serve.
- **No revision pinned yet.** Add `--revision <sha>` when you download; the
  server prints the revision it finds at startup.
- **Gemma repos on the Hub have been gated.** A 401/403 from `hf download`
  means accepting the license on the model page and `hf auth login`.
- **Attention backend:** none is passed; SGLang picks `triton` for Gemma 4 on
  this GPU, which image inputs need.
- **Thinking is off by default** in Gemma 4's template, unlike Qwen's; turn it
  on per request with `chat_template_kwargs: {"enable_thinking": true}`.

### Qwen3.8-Flash-Next

[`models/qwen3.8-flash-next.sh`](models/qwen3.8-flash-next.sh): the 176B MoE
(125B + a 51B n-gram table, 6B active) on one Spark, NVFP4, with its own MTP
head. Flags from the SGLang cookbook's single-Spark cell; the n-gram table is
read in place from the checkpoint (below).

```bash
HF=~/spark/venv/bin/hf
$HF download RadixArk/Qwen3.8-Flash-Next-NVFP4 --revision <sha> \
  --local-dir /models/RadixArk/Qwen3.8-Flash-Next-NVFP4   # 126 GiB, table and MTP head inside
./serve.sh qwen3.8-flash-next                    # serves as "qwen3.8-flash-next" on :8888
python3 patches/test_gb10_ple_mmap.py            # optional, CPU only: the patch below
```

**Where the n-gram table lives.** The checkpoint is 126 GiB on 121.6 GiB of
usable memory; it fits because the 47.7 GiB FP8 table stays on the NVMe and
the GPU reads its rows through the host page tables (16 rows per token).
Stock SGLang does that from a *copy*: `--ple-offload-backend file` creates a
sparse 47.7 GiB file under `$SGLANG_CACHE_DIR/ple` and the weight loader
writes the whole table into it on every boot, ~10 minutes into a fresh file
and ~55 into a filled one (the cookbook's advice: delete it before each
start). This profile skips the copy: `patches/gb10_ple_mmap.py` maps the
checkpoint's own shard tensors (`...ngram_embedding.shard_<k>.weight`)
read-only and points the gather kernel at them. Nothing is written and no
second 47.7 GiB exists; the rest of the file backend stays stock (the device
check, `MADV_RANDOM`, page-cache hints before prefill, the 8 GiB cap on the
table's resident set). `PLE_TABLE=file` switches back to stock for a
comparison. The patch loads through `patches/sitecustomize.py`, only into
this profile's server (`PYTHONPATH`, `GB10_PLE_MMAP=1`), and refuses to run
on an SGLang whose code no longer matches 0.5.20.

**What to check at the first boot:**

- `PLE table: layer <n> read in place from /models/...: <rows> of <rows>
  rows in <k> shards (47.7 GiB F8_E4M3) ..., nothing written`, and later
  `... shard tensors left in place`. No `file-backed mmap` line and nothing new under
  `~/.cache/sglang/ple`.
- The first answer is coherent. Garbage output means the rows are read
  wrong: `PLE_TABLE=file` gives the stock reference to compare with.
- A CUDA fault or `illegal memory access` on the first request: retry with
  `GB10_PLE_MMAP_WRITABLE=1`, which maps copy-on-write instead of read-only
  (in case the GPU needs writable page-table entries; the file is still never
  written). Note which of the two booted: it is the one to keep.

**The plan, and what decides it.** The cookbook measured 27.5 tok/s
single-stream with MTP on this cell; the int4 AutoRound recipe on vLLM does
~66. The difference is the expert kernel (cutlass W4A4 vs Marlin W4A16), not
the engine, so:

1. `./serve.sh qwen3.8-flash-next`, then `bench/perf.py`: boots without the
   copy, and the baseline on this box.
2. `MOE_RUNNER_BACKEND=marlin ./serve.sh qwen3.8-flash-next` (and
   `FP4_GEMM_BACKEND=marlin` for the dense NVFP4 layers): the same weights on
   W4A16 kernels. Near 60 tok/s makes one engine for everything worth it.
   Stock SGLang's load-time repack to Marlin ran out of memory half way
   through the layers here; with marlin the profile adds
   `patches/gb10_marlin_lean.py`, which repacks with one copy less and logs
   `Marlin repack, MoE layer N: allocated ...` per layer (and, if a layer's
   original weights survive the repack, what holds them).
3. Only if 2 does not get there: port the AutoRound checkpoint.

**Measured so far** ([RESULTS](results/RESULTS.md#qwen38-flash-next-one-spark-2026-09-27)):
39.5 tok/s single-stream as in the cookbook's cell, the same on Marlin
(`MOE_RUNNER_BACKEND=marlin`), **46.9 tok/s with the 65K draft vocabulary**,
now the default (`DRAFT_VOCAB`), and **56.7 tok/s with the BF16 side layers
on FP8** (`FP8_SIDE`, default too; HumanEval without thinking 96.3%, the same
as the int4 AutoRound recipe on vLLM). A decode profile (`bench/profile_decode.py`)
put ~11 ms of a ~66 ms step in the two BF16 lm_heads: both now go to FP8
too (`FP8_DRAFT_HEAD`, `FP8_HEAD`, default on): **63.4 tok/s**, HumanEval
97.0% without thinking and 100% with medium thinking. (A Triton GEMM for
the routers and indexer projections, `SKINNY_BF16=1`, gave nothing: SGLang
already overlaps them with other work on a second stream.) `FP8_HC` (default
on) stores the hyper-connection mix weights in FP8: **65.8 tok/s**
single-stream, 212-224 aggregate at 8 streams, HumanEval 97.6% without
thinking and 99.4% with medium thinking; +67% over the cookbook's cell.

**Next steps (2026-11-07, not measured yet).** A decode profile on SGLang
0.5.21 (~54 ms a step) leaves the NVFP4 MoE (~17 ms) and the FP8 Marlin
layers (~19 ms) at the memory's bandwidth; what is left:
- `MTP_EXPERTS=fp4` (the default since: decode 69.3-69.9 tok/s against
  66.7-67.5, accept_len unchanged): the MTP draft's 512
  BF16 experts (~2.3 ms a step, 5 GiB) converted to NVFP4 at load by
  SGLang itself (`--speculative-draft-model-quantization modelopt_fp4`) and
  run as W4A16 on its Marlin MoE (`--speculative-moe-runner-backend marlin`);
  `patches/gb10_mtp_fp4.py` converts on torch if flashinfer's quantizer
  does not build for GB10. Only acceptance can move.
- The FP8 hyper-connection mix kernel: 36.7 us at 4 rows outside the server
  (~180 GB/s); a tile sweep found nothing better.
- Prefill (1.4-1.7K tok/s here against 1.8-2.0K for vllm-flash-ar on the
  same model), from `patches/bench_sglang_gb10_gpu.py`
  ([RESULTS](results/RESULTS.md#kernel-bench-on-sglang-0521-2026-11-07)):
  `FP8_HC`'s path for prefill-sized inputs was an eager chain of five passes
  over the [rows, 10240] gate; it is now cuBLAS plus one Triton pass, x2 a
  mix, ~218 ms saved per 4096-token chunk (on by default with `FP8_HC`).
  The FP8 side layers run on Marlin, a kernel made for a few rows: a
  4096-token chunk's side layers take 364 ms there against 186 ms on
  SGLang's FP8 W8A8 GEMM. `FP8_SIDE_PREFILL=w8a8` (the default since
  HumanEval: 98.2% and 99.4% with medium thinking and every prompt on it)
  sends inputs of 2048+ rows of the four large ones there, the plain
  weight restored from Marlin's layout each call (`patches/gb10_fp8_prefill.py`;
  no second copy in memory): ~133 ms saved a chunk with that gather included.
  Measured: prefill 2K / 8K / 32K / 101K 1666 / 1847 / 1896 / 1785 tok/s
  with the HC fix, 1696 / 1907 / 1965 / 1853 with `w8a8` too (September:
  1458 / 1648 / 1661 / 1499); decode unchanged. `bench/profile_decode.py
  --prefill 16384` profiles a prefill.
- The n-gram table on prefill: those figures were the good runs. Back to back
  the prefill fell to 1.2-1.6K tok/s, the GPU gather taking a fault served
  from storage for hundreds of thousands of table rows a prompt (~35 us each,
  one at a time) although page-cache hints had been sent for them; five
  kernel-side suspects were ruled out (results/RESULTS.md, 2026-11-07).
  `PLE_GATHER=cpu`, the default now, reads a prefill chunk's rows on CPU
  threads, which take their faults in parallel, and hands the GPU a filled
  buffer: **2151-2312 tok/s at 2K-32K and 2114-2137 at 101K, the same in
  every run**, a few hundred major faults a prompt; +40-50% over September,
  above vllm-flash-ar (1.7-2.1K). With `PREFILL_DECODE_INTERVAL=1` (default
  now) the streams already generating pause ~1.85 s at most while a 32K
  prompt prefills, not the whole 12-25 s. The general lesson, for any integration
  that lets a kernel read a file in place: [docs/gpu-file-reads.md](docs/gpu-file-reads.md).

**Memory.** 8 concurrent requests with MTP (5 fp32 GDN slots each, ~113 MB a
slot), 24 without; a 374K-token KV pool at 0.85 (the cookbook's cell: ~93K). `MAMBA_SSM_DTYPE=bfloat16`
halves the slots. Every knob is commented in the profile.

**Other weights with the same layout.** `WEIGHTS` picks the checkpoint by
name: `radixark` (default) or `abliterated`
(edp1096/Huihui-RadixArk-Qwen3.8-Flash-Next-abliterated-NVFP4, RadixArk's
checkpoint with Huihui's abliteration deltas; every patch applies unchanged),
or an absolute path. The served name follows (`qwen3.8-flash-next`,
`qwen3.8-flash-next-abliterated`); `MODEL_DIR` still overrides the directory.
`./serve.sh qwen3.8-flash-next-abliterated` is the same as
`WEIGHTS=abliterated ./serve.sh qwen3.8-flash-next`, as a profile the
service can run.

**Ablation at inference** instead of other weights: `ABLATE=1 ./serve.sh
qwen3.8-flash-next` removes the refusal directions from the RadixArk weights'
residual stream (patches/gb10_ablate.py), with the vectors at `ABLATE_VECTORS`
(Mambavtt/qwen3.8-flash-next-refusal-ablation-vectors, downloaded once; the
profile prints the command if they are missing). `./serve.sh
qwen3.8-flash-next-ablated` is the same as a profile of its own, served as
`qwen3.8-flash-next-ablated`. `ABLATE=<path>` takes another file,
`ABLATE_ALPHA` the strength.

The 27B has the same: `ABLATE=1 ./serve.sh qwen3.8-27b` or `./serve.sh
qwen3.8-27b-ablated`, with msuiche's projective GGUF control vectors for
Qwen3.8-27B (msuiche/Qwen3.8-27B-abliterated-cyber-GLP-49: one pooled direction on
layers 1-63 by default, or a direction per layer on 10-58), applied to
the post-layer residual stream over RadixArk's NVFP4 (`models/qwen3.8-27b.sh`
has the download and the caveats): 83.6 tok/s single-stream against 93.8,
as stock at 8-16 streams.

**LoRA adapters, chosen per request.** `LORA=ablit ./serve.sh qwen3.8-27b`
serves msuiche's same abliteration as a rank-1 PEFT LoRA (`o_proj`, GDN
`out_proj`, `down_proj` of layers 1-63; the files come with the GGUF
download) next to the stock model: `"model": "qwen3.8-27b-sglang:ablit"` gets
the adapter, the plain name the stock model, one server for both.
`LORA="ablit mine=/models/my-adapter"` adds your own (trained on the BF16
`Qwen/Qwen3.8-27B`; SGLang 0.5.21 takes `q/k/v_proj`, `o_proj`,
`in_proj_qkvz`, `out_proj`, `gate/up_proj`, `down_proj` on this model). The
adapter runs on the target only; the DFlash2 draft does not see it. With LoRA
on, SGLang's fused SiLU + FP4-quantize before `down_proj` is off (the LoRA
wrapper cannot take its packed FP4 input), and loading is strict.
`bench/lora_check.py` checks the routing, compares answers with the stock
model's and measures decode per adapter. `models/qwen3.8-27b.sh` has the
details. Measured (2026-12-03): with `LORA=ablit` on, stock requests decode as
without it (89.7 / 21.6 tok/s code / Russian prose against 87.5 / 22.4); an
`:ablit` request 81.9 / 20.0 (-9% / -7%). But the LoRA form of the
abliteration refused prompts the hooks (`ABLATE=1`) answer: RadixArk's MLPs are
W4A4 NVFP4, and a delta computed from the BF16 weights does not cancel what
the FP4 GEMM wrote. Abliterate with `ABLATE=1`; it composes with `LORA=` for
other adapters.

### Qwen4-35B-A3B on SGLang 1.0.1

`models/qwen4-35b.sh` serves Qwen4-35B-A3B natively on SGLang 1.0.1 (2026-12-22), the first
release with the model. The Docker lane on the day-0 image is
[`sglang-qwen4/`](sglang-qwen4/README.md); the weights directories are the same.

```bash
scripts/test-qwen4-profile.sh       # the profile against stubs (13 checks)
./serve.sh qwen4-35b install        # SGLang 1.0.1 into venv-sglang-1.0.1
./serve.sh qwen4-35b                # NVFP4 + FP8 hooks, MTP 3/1/4, sojufx's flags; "qwen4-35b" on :8888
STRATEGY=dflash2 ./serve.sh qwen4-35b   # RadixArk's DFlash2 draft (bare code)
python3 bench/perf.py --only decode decode-ru decode-en
```

- **Defaults:** RadixArk's NVFP4 (`b5e5f103`, with Qwen's updated MTP head), MTP 3/1/4 and its BF16
  layers and heads in FP8 at load (`FP8_*=auto`, since 2026-12-24, as `sglang-qwen4/`; the DFlash2
  draft of [sojufx's recipe](https://github.com/sojufx/Qwen4-35B-A3B-NVFP4-DGX-Spark-Recipe),
  182 tok/s code there, is `STRATEGY=dflash2`). Their stock flags (ReplaySSM verify, GDN checkpoints every 1024 tokens
  at level 3, sleep on idle, strict thinking budgets, the 12.1a arch environment) are knobs, on
  by default. `WEIGHTS=fp8`, `STRATEGY=mtp|off`.
- **CUDA:** 1.0.1 needs PyTorch 2.15 for CUDA 13.4, which needs nvJitLink 13.2+, so this profile
  installs without the CUDA 13.0 hold (`SGLANG_CONSTRAINTS` empty, the cu134 index added). The
  driver stays 580 (CUDA 13.0). A CUDA 13.4 PyTorch ran on it in `vllm-ling/`; JIT kernels use the
  host's CUDA 13.0 nvcc. What can still fail is PTX compiled at run time for a newer CUDA
  (`cudaErrorUnsupportedPtxVersion`). The first boot will show it.
- **Patches** (`patches/gb10_qwen4.py`, import hooks): LoRA dimensions for the Qwen4 class
  (1.0.1 still lacks them; `LORA=name=DIR`), and the text `<image>` no longer counts as an image.
- Resolved for aarch64 / Python 3.12 (210 packages; torch 2.15.0+cu134, sglang-kernel 0.4.12
  with sm_121a, flashinfer 0.7.7). Needs `python3.12-dev` (Python.h, for Triton), which DGX OS
  lacks: `sudo apt install python3.12-dev build-essential`.
- **Runs on driver 580** (2026-12-24): CUDA 13.4 PyTorch, the kernels JIT-compiled with the
  host's nvcc 13.0, no PTX errors. Measured with `bench/perf.py`, one stream, thinking off,
  against `sglang-qwen4/` (the day-0 image) on the same weights and flags:

  | | code | Russian prose | English prose |
  |---|---|---|---|
  | native 1.0.1, DFlash2 | 98.5 tok/s (accept 3.8-5.4) | 40.2 | 56.8 |
  | Docker day-0, DFlash2 | 114.9-120.6 (4.9-5.7) | 42.1-42.3 | 55.0-56.7 |
  | native 1.0.1, MTP 3/1/4 + 32K list | 88.6 (3.2-3.5) | 58.5 | 61.4 |
  | Docker day-0, MTP 3/1/4 + 32K list | 93.2 (3.0-3.6) | 61.3 | 63.2 |

  A DFlash2 round takes the same ~44 ms on both; on code 1.0.1 accepts fewer drafted tokens
  (~4.3 against ~5.2), hence -14%. MTP is 3-5% slower on 1.0.1, prose level within the spread.
  So the SGLang version is not what separates this box from sojufx's 182 tok/s; the Docker lane
  stays the faster one for now, this profile the one without Docker and with patches as import
  hooks.

### Ornith 1.5 35B-A3B

[`models/ornith-1.5-35b.sh`](models/ornith-1.5-35b.sh): a Qwen3.5-35B-A3B
finetune (hybrid GDN, 256-expert MoE, ~3B active, a reasoning model). By
default Ornith AI's FP8 checkpoint with Ornith AI's DFlash draft and the
GDN projections the checkpoint keeps in BF16 moved to FP8 (`FP8_SIDE`):
**97.6 tok/s** single-stream (39.8 with neither), 353 tok/s aggregate at 16
streams, HumanEval 98.2% with medium thinking. `WEIGHTS=bf16` takes the original and quantizes it to FP8 at load. r0b0tlab's NVFP4 W4A16
checkpoint (`WEIGHTS=w4a16`) answers one token repeated on SGLang 0.5.20,
with or without a draft
([RESULTS](results/RESULTS.md#ornith-15-35b-a3b-one-spark-2026-09-29)).

```bash
$HF download ornith-ai/Ornith-1.5-35B-A3B-FP8 --local-dir /models/Ornith-1.5-35B-A3B-FP8
$HF download ornith-ai/Ornith-1.5-35B-A3B-DFlash --local-dir /models/Ornith-1.5-35B-A3B-DFlash
./serve.sh ornith-1.5-35b                        # FP8 + DFlash, serves as "ornith-1.5-35b"
SPEC=off ./serve.sh ornith-1.5-35b               # without the draft
```

**Faster MoE kernels, tuned on this machine.** SGLang 0.5.20 has no Triton
MoE config for this model on GB10 (the boot log says "Using default MoE
kernel config"), and the MoE is about half of a decode step. SGLang's own
tuner, from the source of the same version, writes the missing files;
`MOE_TUNED=1` makes the profile load them from `moe-configs/`
(`SGLANG_MOE_CONFIG_DIR`). The file tuned for Ornith is committed there, but
measured within noise of SGLang's defaults, so it is off by default:

The tuner imports `ray`, which SGLang itself does not need; it goes into a
venv of its own that sees the server's packages through a `.pth` file, so
the serving venv stays as locked:

```bash
git clone --depth 1 --branch v0.5.20 https://github.com/sgl-project/sglang ~/sglang-src
~/spark/venv-sglang-0.5.20/bin/python -m venv ~/spark/venv-moe-tune
~/spark/venv-sglang-0.5.20/bin/python -c 'import site; print(site.getsitepackages()[0])' \
  > "$(~/spark/venv-moe-tune/bin/python -c 'import site; print(site.getsitepackages()[0])')/sglang-venv.pth"
~/spark/venv-moe-tune/bin/pip install ray
# v0.5.20's tuner fails on FP8 per-channel checkpoints (block_shape [0, None])
# and would time per-tensor scales; this fixes both in the clone:
python3 scripts/patch-moe-tuner.py ~/sglang-src/benchmark/kernels/fused_moe_triton
cd ~/sglang-src/benchmark/kernels/fused_moe_triton
# the server stopped (the tuner needs the GPU); --disable-shared-experts-fusion
# keeps E=256, the shape the server looks up
~/spark/venv-moe-tune/bin/python tuning_fused_moe_triton.py \
  --model /models/Ornith-1.5-35B-A3B-FP8 --tp-size 1 --dtype fp8_w8a8 --per-channel-quant \
  --disable-shared-experts-fusion --tune \
  --batch-sizes 1 2 4 8 16 24 32 48 64 96 128 256 512 1024 2048 4096 8192
# then copy the E=256,N=512,...json file(s) it writes to
#   native/moe-configs/configs/triton_3_7_1/   (the version in the boot log's path)
# and restart with MOE_TUNED=1: the boot log then says "Using MoE kernel config from .../moe-configs/..."
# Time: 25 min to 1 h 45 per batch size on GB10 with the default search space,
# growing with the size, and nothing is written until the last one: do not stop
# it. The patched tuner also logs each size's winner ("GB10_BEST ..."), so a run
# that had to stop still yields a file:
#   grep GB10_BEST tune.log | python3 scripts/moe-configs-from-log.py E=256,...json
# Decode on this profile is at most 16 requests x 8 draft tokens = 128 tokens
# a step; --batch-sizes 1 2 4 8 16 24 32 48 64 96 128 covers it in about half
# the time (prefill then uses the 128 config).
```

---

### MiMo-V2.6-Flash on two Sparks

[`models/mimo-v2.6-flash.sh`](models/mimo-v2.6-flash.sh): Xiaomi's 309B MoE
(15B active; MXFP4 routed experts, block FP8 elsewhere, BF16 routers; DFlash
draft in `dflash/`), from the SGLang cookbook's MiMo-V2.6 recipe. The
checkpoint is ~165 GiB, so it runs tensor-parallel over two Sparks (TP=EP=2,
~83 GiB each) on the direct ConnectX-7 link, on SGLang 0.5.21 (the first
release with MiMo's MXFP4 expert loading). Kernels changed for GB10: Marlin
MoE (W4A16), Triton attention (sink bias + sliding window), no DeepEP.
Unmeasured.

```bash
# both Sparks: the whole checkpoint, and the 0.5.21 venv
$HF download XiaomiMiMo/MiMo-V2.6-Flash --local-dir /models/XiaomiMiMo/MiMo-V2.6-Flash
sudo apt install ffmpeg            # for torchcodec, which the MiMo-V2 processor imports
./serve.sh mimo-v2.6-flash install  # 0.5.21 + torchcodec (EXTRA_PACKAGES)
NODE_RANK=0 HEAD_ADDR=10.10.10.1 ./serve.sh mimo-v2.6-flash   # Spark A: the API
NODE_RANK=1 HEAD_ADDR=10.10.10.1 ./serve.sh mimo-v2.6-flash   # Spark B: worker
```

`HEAD_ADDR` is Spark A's address on the link; NCCL / Gloo are pinned to its
interface (`LINK_IF` to override; `NCCL_DEBUG=INFO` should show `NET/IB`).
Knobs to measure: `DRAFT_TOKENS` (8, the cookbook's), `MOE_RUNNER_BACKEND=
flashinfer_mxfp4`, `EP=1`, `KV_CACHE_DTYPE=fp8_e4m3`; `WEIGHTS=rl` for the
-RL checkpoint.

### Ling-3.0-flash

[`models/ling-3.0-flash.sh`](models/ling-3.0-flash.sh): inclusionAI's 124B
text MoE (5.1B active; 35 KDA linear-attention layers + 7 gated MLA; thinking,
tool calls, native 256K context) with its built-in MTP layer as the draft
(NEXTN, 3 steps / 4 tokens), on stock SGLang 0.5.21, the MXFP4 export
(65.6 GiB) by default; MTP off by default (below). NVIDIA measured this model on one Spark at 36.1 tok/s
for the cookbook recipe and 102.9 with Humming MoE kernels, an FP8 lm_head and
MTP (a repetitive greedy test; on GSM8K 37.8 -> 53.9 tok/s, accuracy
unchanged), on inclusionAI's own SGLang branches. Here, on the release:
- MTP (`MTP=1`) as theirs; 0.5.21 does not point the draft at the target
  checkpoint for this architecture, so the profile passes it. On stock 0.5.21
  the drafts are rejected: accept length 1.02-1.12 and decode 19.3-23.6 tok/s,
  with the FP8 heads and without them (the log showed the draft sharing the
  target's FP8 head; layer 42 is complete in the checkpoint). Off by default
  until a release drafts with this model.
- The FP8 lm_head is this project's `patches/gb10_fp8_side.py` (as in the
  Flash-Next profile), with the draft running the converted head too: the
  draft-sharing trap NVIDIA describes (accept length 1.00) cannot happen,
  and a test covers Ling's layout.
- No Humming: Ling clamps the experts' SwiGLU after SiLU in layers 35-41,
  and the Humming runner (0.5.21 and 0.5.22) drops that clamp; so does the
  Marlin runner. The profile refuses both and runs flashinfer_mxfp4 (fp4) or
  triton (`WEIGHTS=int4`), which apply it. The same holds for the VL profile,
  whose int4 default moved from SGLang's Marlin pick to triton.
- No generation_config.json in the repository: the profile's header gives the
  one-line file that makes the card's sampling (0.6 / 0.95 / 20) the default.
- Attention on flashinfer with 64-token pages (`ATTENTION_BACKEND`,
  `PAGE_SIZE`), as inclusionAI's notebooks run it: without the flag SGLang
  0.5.21 picks triton, whose MLA prefill made long prompts crawl.
**Not valid yet** (2026-11-04): on the same setup `bench/consistency.py` got
"!!!!..." for every answer and no logprobs (NaN logits), so the numbers below
are the speed of garbage; being traced, and `bench/perf.py` now flags such
answers. Measured here (2026-11-04, GX10): **44.5-44.7 tok/s** single-stream decode
with `MTP=0` and the FP8 head (NVIDIA: 43.9 for the same recipe); prefill
**3257 / 3775 / 3791 / 2963 tok/s** at 2K / 8K / 32K / 101K on flashinfer,
against 3019 / 3479 / 1222 / 442 in the first run (triton, MTP on).

```bash
scripts/mem-prep.sh idle && $HF download inclusionAI/Ling-3.0-flash-fp4 --local-dir /models/inclusionAI/Ling-3.0-flash-fp4
./serve.sh ling-3.0-flash install && ./serve.sh ling-3.0-flash
```

### Ling-3.0-flash-VL

[`models/ling-3.0-flash-vl.sh`](models/ling-3.0-flash-vl.sh): inclusionAI's
~125B vision-language MoE (5.1B active; KDA linear attention + gated MLA;
images and video, thinking, tool calls; no draft) on one Spark, from the
SGLang cookbook's recipe, whose DGX Spark cells are verified: the MXFP4
export at TPOT 30.2 ms single-stream (~33 tok/s, 8K in) and 1,070 tok/s
in+out at 16 streams, the GPTQ INT4 one at 44.2 ms. SGLang 0.5.21 picks the
flashinfer_mxfp4 MoE path on GB10 by itself; `WEIGHTS=int4` runs on triton
here (the SwiGLU clamp above). `WEIGHTS=int4`, `YARN=0` (native
128K instead of the recipe's 256K YaRN x2). Unmeasured here.

```bash
scripts/mem-prep.sh idle && $HF download inclusionAI/Ling-3.0-flash-VL-fp4 --local-dir /models/inclusionAI/Ling-3.0-flash-VL-fp4
./serve.sh ling-3.0-flash-vl install && ./serve.sh ling-3.0-flash-vl
```

## NVIDIA's QAD Flash-Next on vLLM: `vllm-b12x/`

[`vllm-b12x/`](vllm-b12x/README.md) serves `nvidia/Qwen3.8-Flash-Next-FP4-Local`
(QAD NVFP4, ~96 GiB; GPQA 91.5% against 92.2% for BF16 on its card), which
SGLang cannot load, in the card's community vLLM container
(`eugr/spark-vllm-b12x`, pinned by digest in `image.lock`) with the card's
DGX Spark flags as knobs, on :8888 so `bench/` works unchanged. For an A/B on
answers against the RadixArk build. Unmeasured.

## Inkling-2-Mini on SGLang's own container: `sglang-inkling/`

[`sglang-inkling/`](sglang-inkling/README.md) serves
`thinkingmachines/Inkling-2-Mini` (26.4B looped MoE, 3.4B active, 5.4B
effective with three loop passes, text and images, ~18 GiB with its bundled
DSpark draft) in LMSYS's `lmsysorg/sglang:inkling-2-mini` image, pinned by
digest in `image.lock`: support is still an open SGLang PR (#51926), so no
release venv loads it. Default since 2026-11-28: incoai's separate DFlash2
draft (`incoai/Inkling-2-Mini-DFlash2`, ~1 GB) with its SGLang patch, vendored
in `patches/`: 74.5 tok/s on code, 39.2 on prose, 565 at 32 streams,
HumanEval 159/164 (vLLM's DSpark, same session: 55.3 / 21.6 / 377). The
cookbook's two DGX Spark recipes (DSpark with 8 draft tokens, or plain
decode) stay as `STRATEGY=`, on :8888. Once a release carries the model it
becomes a `models/` profile.

[`sglang-inkling-diffbot/`](sglang-inkling-diffbot/README.md) runs Diffbot's recipe for the same
model (`diffbot/Inkling-2-Mini-DFlash2-DGX-Spark`, Apache-2.0, fetched at a pinned revision). It
uses the same image and weights (1fb4134b, hard-linked to ours), with their kernels and their t5a
drafter for agentic coding. Their card gives 5,827 tok/s prefill at 35K and 101 tok/s decode at 2K
(not measured here). Same port and model id, no key, with our thinking switch added.

## Inkling-2-Mini on vLLM's container: `vllm-inkling/`

[`vllm-inkling/`](vllm-inkling/README.md) is its vLLM twin: the same
weights, port and model id, in `vllm/vllm-openai:inkling-2-mini` (vLLM >=
0.35.0 is not released yet), pinned in `image.lock`, with the vLLM recipe's
`dgx_spark_gb10` command (DSpark with 7 proposals and probabilistic draft
sampling, context 262144) as knobs, at `--gpu-memory-utilization 0.8`
instead of vLLM's default 0.9. For an engine A/B on one model; its README
puts the two recipes and their measurements side by side.

## GigaChat 4 37B-A4B on SGLang's nightly container: `sglang-gigachat4/`

[`sglang-gigachat4/`](sglang-gigachat4/README.md) serves Sber's
`ai-sage/GigaChat4-37B-A4B` (37B MoE, 4B active, GDN + MLA/DSA hybrid, FP8,
MTP and DFlash2 drafts bundled; Russian-first tokenizer: 63 tokens for a
Russian paragraph that takes Qwen3.8 72; noncommercial license) in
`lmsysorg/sglang:nightly-dev-cu13-20261203-daba845f`, pinned in `image.lock`:
the model is in SGLang main, not in a release, and the nightly wheels are
x86_64 only. Two container patches: SGLang's SM120/SM121 sparse MLA kernel,
gated to GLM, opened to GigaChat 4 (same MLA geometry as DeepSeek), and
`enable_thinking` mapped to the template's own `reasoning` switch. Measured
(2026-12-03, MTP, one stream): 58.7 tok/s code, 43.3 Russian prose, 40.8
English prose; DFlash2 is 2-3x slower here (a step costs ~175 ms), not
diagnosed yet.

## Qwen4 35B-A3B on SGLang's qwen4 container: `sglang-qwen4/`

[`sglang-qwen4/`](sglang-qwen4/README.md) serves `Qwen/Qwen4-35B-A3B` (handbook in Russian:
[`docs/qwen4-35b.md`](docs/qwen4-35b.md); as a service: `sglang-qwen4/install-service.sh`) (35B
MoE, ~3B active, GDN + QSA hybrid, n-gram embeddings, images and video,
Apache-2.0) in `lmsysorg/sglang:qwen4`, pinned in `image.lock`, with the
SGLang cookbook's DGX Spark recipe as knobs: RadixArk's NVFP4 (default since
2026-12-24, with its BF16 layers and heads in FP8 at load), FP8 or BF16 weights (`WEIGHTS`), the MTP head or RadixArk's DFlash2 draft
(`STRATEGY`). Its tokenizer is Flash-Next's, so `DRAFT_VOCAB=ru|en` reuses
Flash-Next's draft lists, `ru` by default. Measured (FP8, MTP + `ru` list,
one stream): 65.4 tok/s code, 46.7 Russian prose, 48.7 English prose; the
list alone is +20-26%. sojufx's flags are knobs there now (on by default), and
the pins moved to Qwen's updated MTP head. NVFP4 (2026-12-24): DFlash2 120.6
tok/s code, MTP 60.5 Russian / 64.2 English (+28-42% on FP8). With the BF16 dense layers
and heads in FP8 at load (`FP8_SIDE`, `FP8_HEAD`): MTP 128.8 code / 83.0 Russian / 87.2
English, DFlash2 134.2 code; HumanEval 93.9% thinking off, 97.6% (98.2% without the one
truncated) thinking on (MTP + FP8). The same model natively on SGLang 1.0.1: `models/qwen4-35b.sh`. `train/` holds the LoRA training probe for it
(`train/probe.sh`: transformers 5.26 on the FP8 checkpoint, PEFT on attention
and GDN, memory and speed per sequence length).

## Mistral 5 Nano Preview (NemoChonk 95B-A7B) on vLLM: `vllm-nemochonk/`

[`vllm-nemochonk/`](vllm-nemochonk/README.md) serves
`mistralai/NemoChonk-Nano-95B-A7B-Preview`:
- 95B MoE, 6.7B active; GDP linear attention + sparse MQA; 1M context; MTP,
  images, tools;
- Mistral 5 Ecosystem Open-Weight License, a modified MIT: a separate license
  for a model-as-a-service business or above USD 1B revenue.

It runs by tonyd2wild's community recipe (Apache-2.0). Mistral's vLLM fork has no GB10 path, as its MoE kernel needs tcgen05. The
recipe sends sm_121 down the Hopper route with Humming's kernels, quantizes the
BF16 trunk to INT4 at load (`VARIANT=E32`; `E` and `B` are closer to the
checkpoint) and runs in a vllm-omni nightly, pinned here in `image.lock`. The
recipe is cloned at a pinned commit, not copied.

Measured as is (2026-12-19, E32, MTP 3), with reasoning at `low` because it cannot be
switched off:

| | |
|---|---|
| Decode, code | 63.1 tok/s |
| Aggregate at 16 streams | 232 tok/s |
| Prefill | ~3,000 tok/s up to 101K tokens |
| Time to first token | 300 ms |

[`vllm-nemochonk-sojufx/`](vllm-nemochonk-sojufx/README.md) runs sojufx's recipe beside it
(Apache-2.0, cloned at a pinned commit, not copied), with the same port, model id and no key:
- his NVFP4 checkpoint (66.3 GB), with the trunk quantized to NVFP4 at load;
- his sparse 4-bit expert kernel for decode;
- an FP8 head with a 2-bit screen, MTP 1, adaptive top-k experts;
- 4 requests at once.

By his README (not measured here): 91.9 tok/s at one stream, 204 at four, prefill ~4,540 tok/s.
His KL is 0.089 to his own BF16-trunk reference, not to stock.

Russian prose and quality are not measured yet. `bench/` now falls back to a top-level
`reasoning_effort` when a server refuses `chat_template_kwargs`, as this one does.

## Muse Glimmer 1.5 30B NVFP4 on vLLM, with LoRA: `vllm-muse-glimmer/`

[`vllm-muse-glimmer/`](vllm-muse-glimmer/README.md) serves
`meta-models/Muse-Glimmer-1.5-30B-NVFP4`:
- Meta's dense 30B, QAD NVFP4, 17.4 GB;
- the DFlash-2 drafter, 1M context, images and video, Apache-2.0.

It runs as vLLM's official DGX Spark recipe does, in the `muse-glimmer-15` image pinned in
`image.lock`, with pinned weights. On top of that, LoRA adapters on the unchanged official
weights (`LORAS`, runtime loading with `LORA_RUNTIME=1`).

The default adapter is grumd0's rank-1 LoRA that applies OpenUncensored's
abliteration to the NVFP4 weights (7.5 MB; KLD 0.008; refusals 100 → 6 of 100 by its card).
Its tensors were recomputed here from the edit file and Meta's weights (layers 0, 27, 51:
relative difference 1.4e-6).

The handbook (Russian): [`docs/muse-glimmer.md`](docs/muse-glimmer.md).

`lora/edit_to_lora.py` turns any directional edit into such an adapter: the first tool for
LoRA "hooks" of our own. Published single-stream speed 32-77 tok/s, depending on setup.

[`vllm-muse-diffbot/`](vllm-muse-diffbot/README.md) runs Diffbot's serving stack for the same
model beside it (`diffbot/Muse-Glimmer-1.5-30B`, Apache-2.0, fetched at a pinned revision):
- FP8 and NVFP4 kernels for long prompts;
- its own agentic-coding drafter with draft trees;
- LoRA through vLLM's, with its fused prompt kernels off (the hooks adapter: 99.1%, no
  general-knowledge searches, as here).

Same port, model name and (no) key as `vllm-muse-glimmer/`, so clients don't change. Which to
run when (handbook §3a): one to four sessions with long prompts, Diffbot's (prefill ~2x,
decode +11-48%); eight streams and more, several adapters or runtime loading, ours (1.3-2.3x
the aggregate).

On the NVIDIA forum's one-Spark comparison it prefills 512K about 5x faster than tonyd2wild's
stack.

Adapters of our own train on the Spark (`train/`): Meta's NVFP4 weights dequantized to BF16,
the MLP inputs rounded as vLLM rounds them, LoRA r16 on 364 modules at ~94 tok/s and 70 GiB
at 4K tokens (measured 2026-12-24). The training copy's logprobs match the server's to about
twice vLLM's own run-to-run spread, and a probe adapter trained there changed vLLM's
answers as trained. First real adapter: the hooks pilot (`train/hooks/`, `train/sft.sh`).
Next: the same hooks over the user's own notes library (iA Writer, shared with Rebox and Hermes):
`train/notes/`, with one tool protocol both clients speak (`train/notes/PROTOCOL.md`).

## Ling-3.2-air on vLLM: `vllm-ling/`

[`vllm-ling/`](vllm-ling/README.md) serves
`primitive-ai/Ling-3.2-air-NVFP4A16` (124B MoE, 5.5B active, images and video,
NVFP4 W4A16 experts, ~73 GiB) in a vLLM nightly container pinned in
`image.lock`, with the card's command as knobs, on :8888. Measured: 22.7
tok/s plain and 42.3 with MTP, HumanEval 93.9% without thinking, 98.2% with.

## ERNIE 5.5 Flash Preview on two Sparks: `vllm-ernie/`

[`vllm-ernie/`](vllm-ernie/README.md) serves ERNIE-5.5-Flash-Preview (280B
MoE, 14B active, MXFP4 + FP8, DSpark, 1M context, 154.5 GiB) TP=2 + EP=2 across
two Sparks on vLLM 0.32.0 + Baidu's vLLM-ERNIE, in an image built here with
every source pinned: with jjang-ai's ernie-5.5-dgx-spark runtime and its
launcher (`PROFILE=spark`) or as released (`PROFILE=stock`). DealignAI's
abliterated weights by default, Baidu's official ones with `WEIGHTS=baidu`.
Not run here yet.

## Flash-Next as Intel's AutoRound int4 on vLLM: `vllm-flash-ar/`

[`vllm-flash-ar/`](vllm-flash-ar/README.md) is the int4 AutoRound recipe
(Saren-Arterius's fork of blazux/qwen3.8-Flash-DGX, Apache-2.0, in the copy
this project's owner ran for weeks): Intel's W4A16 experts on GPTQ-Marlin, an
int8 lm_head, fp8 side layers, the fp8 n-gram table mmapped from NVMe, ~68 GiB
resident, prefix caching fixed, a never-evict pin for a long system prompt, a
deterministic QSA top-k, in Docker on the official Flash-Next vLLM image. Its
numbers: 65.8 tok/s single-stream, 259 aggregate at 8 streams, 2,100-2,300
tok/s prefill to 105K, against 65.8 / 212-224 / 1,450-1,660 for
`models/qwen3.8-flash-next.sh` on SGLang; HumanEval without thinking 96.3%
(the SGLang profile 97.6%). Moved here with: blazux's tool-call parser fixes
12-13 for the same base image (a tool call shown as an example in a code
block no longer becomes a call), port 8888 and the model id
`qwen3.8-flash-next` (plus the old `qwen`), `RESTART=no`, new knobs (the
prefill chunk, Marlin's atomic adds, CPU pinning, `EXTRA_ENV`), a
`prepare.sh` that takes relative paths and pinned source revisions, and this
project's guards; `build.sh`, `download.sh`, `serve.sh`, `stop.sh`,
`status.sh`. Its README lists every change.
`ABLATE=1 ./serve.sh` there projects a refusal direction out of every writer of
the model's four residual streams at inference, from the same Mambavtt vectors
as the SGLang profile's `ABLATE=1` (its README, patch 17; unmeasured).

[`vllm-flash-v034/`](vllm-flash-v034/README.md) runs the same weights on stock
vLLM 0.34.0 (pinned by digest) beside it, as a second engine: 0.34 reads the
n-gram table from disk itself, and the folder adds the int4+fp8 hybrid dispatch,
the int8 lm_head, a lean copy of the table and a checkpoint view (links, a merged
index). Same port and model ids, one at a time; the first boot is still to come.

## DeepSeek-V4.1-Flash on two Sparks: `tensorfold-dsv41/`

[`tensorfold-dsv41/`](tensorfold-dsv41/README.md) serves
DeepSeek-V4.1-Flash-1017 (EXL3 2.9 bpw, 196 GiB plus 189 GiB of Engram
tables on NVMe, 1M context) across both Sparks, TP=2 over the CX7 cable, on
TensorFold (bertholomus's V4.1 port in Elevatormusic's fork: forced tool
calls, structured output under speculative decoding, fault isolation). It is
Elevatormusic's recipe (Apache-2.0) with the launch reshaped like ours:
`config.sh` knobs, `config.local.sh` for the pair's addresses, `./serve.sh`.
Their numbers: 92 / 57 tok/s decode on code / prose, 4 requests (140 tok/s
aggregate), ~2,000-2,200 tok/s prefill to 128K; quality not measured. It
holds both machines whole. Its `host-tuning.sh` (no swap for the engine,
compaction off, earlyoom set to stop the engine first) changes the host's
memory settings system-wide, also for the SGLang profiles, until `--undo`.
Unmeasured here.

## The same DeepSeek on tuned vLLM: `vllm-dsv41/`

[`vllm-dsv41/`](vllm-dsv41/README.md) serves the same model from the same two
weight folders on sudoingX's tuned vLLM with styles01's 1017 overlay
(styles01's GHCR image, pinned by digest), TP=2 across both Sparks, on :8888
under the same model id as `tensorfold-dsv41/`: `pull.sh`, `repack.sh` (the
serving tree as hard links, built without touching the source folders, unlike
the original script), `serve.sh`, and `depth-sweep.py` for the DSpark
round-cost table its adaptive depth policy needs. Their numbers: code tie with
TensorFold, prose and structured 10-15% lower, 262K context, 2 requests, images
checked. Unmeasured here.

## GLM-5.3-Flash on two Sparks, TensorFold: `tensorfold-glm53/`

[`tensorfold-glm53/`](tensorfold-glm53/README.md) runs MiaAI-Lab's recipe
(TensorFold 0.6.0 with 123 patches, EXL3 4 bpw routed experts, DFlash2
drafts, 1M context, images; Apache-2.0) from a checkout pinned by commit,
with this project's pair, a Hugging Face cache under `/models`, :8888 and the
one-server-at-a-time checks: `setup.sh` (her `prepare.sh`: image, download,
rsync to the worker), `serve.sh`, `stop.sh`, `status.sh`. LimeChain's matched
bake-off puts it at 114 tok/s for one short request and 528 aggregate at 8
(vLLM TP2 NVFP4: 37 / 185); `PARALLEL=8` and effort High are their production
settings. The DFlash2 drafter is CC BY-NC-ND (non-commercial). Unmeasured here.

## GGUF models on llama.cpp: `llamacpp/`

GLM-5.3-Flash (320B) in GSQ-RCO GGUFs needs llama.cpp with PR 27773, not
SGLang. `llamacpp/` builds it at the pinned commit and serves it on one
Spark (3.0-bit, text only, a proof that it runs) or across two over the
direct cable with llama.cpp RPC (3.5-bit + vision): `llamacpp/README.md`.

## Moving from the Docker toolkit / SparkStation

For a Spark that runs an earlier version of this recipe. The weights and the
draft are the same, so nothing needs downloading again.

1. **Stop the old server**: `./stop.sh` in the toolkit checkout, or
   `sparkstation stop`. Either holds most of the GPU memory, and the toolkit
   also holds :8888.
2. **Point the profile at the weights you have**: `MODEL_DIR` / `DRAFT_DIR`
   in `models/qwen3.8-27b.sh`
   to the snapshot directories in the toolkit's cache (step 3), e.g.
   `~/spark/Qwen3.8-27B-SGLang-DGX-Spark/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B-FP8/snapshots/017b9c7a…`.
   Nothing is copied or downloaded. To move them somewhere tidier later, see
   [`docs/cache-transfer.md`](docs/cache-transfer.md).
3. **Install and serve**: steps 2, 5 and 6 above. `./serve.sh install` reuses
   the venv for `SGLANG_VERSION` if it exists.
4. **Carry your flags over.** Your `DF_EXTRA` maps to the knobs in
   `models/qwen3.8-27b.sh`. For example, this toolkit run

   ```bash
   DF_EXTRA="--model-path Qwen/Qwen3.8-27B-FP8 --revision 017b9c7a… \
     --mamba-ssm-dtype bfloat16 --kv-cache-dtype fp8_e4m3 --mem-fraction-static 0.85 \
     --max-mamba-cache-size 160 --max-running-requests 32 --cuda-graph-max-bs-decode 32 \
     --speculative-num-draft-tokens 10" ./start-dflash.sh
   ```

   is the profile as committed, except `MEM_FRACTION=0.80`. The toolkit's own
   flags (flashinfer, 8192-token chunks, no prefill graphs, extra_buffer,
   parsers, metrics, CPU pinning) are all carried over.
5. **Benchmarks.** `bench/` now defaults to `http://127.0.0.1:8888/v1` with no
   API key. Behind the SparkStation gateway you had to set
   `GB10_BASE_URL`/`GB10_API_KEY`/`GB10_METRICS_URL`; natively none of them
   are needed.

Once the native server has booted, the toolkit's image and SparkStation can
go. Keep the toolkit checkout for as long as the profile points into its
cache.

---

## Traps

Each of these cost real time.

- **Pin the revision when you download, not just the draft.** `hf download`
  without `--revision` takes the repo's mutable default. Upstream moved the
  NVFP4 default off the pinned `554ebba9` on 2026-08-22, and an unpinned
  launch served the newer `319f741c` for days before anyone noticed: the boot
  log does not say which revision loaded. `serve.sh` loads local directories
  only, and prints the revision each one holds at startup; `unknown` means a
  directory it cannot vouch for.
- **earlyoom kills the server at 0.85** (unless `scripts/host-tuning.sh`
  moved its threshold to 1 GiB). Memory is unified, so
  `--mem-fraction-static` prices the host's memory too. 0.85 of 128 GB leaves
  ~8 GB, which is exactly DGX OS earlyoom's SIGTERM threshold, and the first
  long prefill or graph capture dips under it: the scheduler dies with
  `exit code -15` and no traceback (`journalctl -u earlyoom` shows the kill).
  SGLang's own GB10 sweep lost 15 of 48 configs at 0.85 and none at 0.80, and
  FP8 + bfloat16 state + DFlash2 (this default) was among the most exposed.
  0.85 ran fine here under Docker; `MEM_FRACTION=0.85` is yours to try. At
  0.80 the KV pool is roughly 150K tokens smaller, which short-prompt
  concurrency never notices.
- **mem-fraction is not a perf lever.** 0.82 / 0.85 / 0.90 all measure the
  same: concurrency is bound by GDN slots, long context by prefill. Above
  0.85, also pass `--max-total-tokens 1048576` in `EXTRA_ARGS`: an uncapped KV
  pool grows but nothing uses it, and the lost headroom cost 18% at 32 streams.
- **The first boot is slow, and the very first FP8 boot is very slow.**
  Kernels are compiled and autotuned on first use; the Docker build's first
  FP8 boot took 77 minutes, later boots 5.5 (NVFP4: 3.4). Don't kill a quiet
  first boot. The caches are `~/.cache/flashinfer` and `~/.triton`; deleting
  them, or changing the FlashInfer/Triton version, pays it again.
- **`fatal error: Python.h` at boot, then "Triton is not supported on current
  platform".** Triton builds a C launcher on first use and needs the Python
  headers; the Docker image had them, DGX OS doesn't:
  `sudo apt install python3.12-dev`. `00-check-host.sh`, `install` and
  `serve.sh` now check for them (and for a C compiler) before anything else.
- **`Ninja build failed`, compilers `Killed` (code 137), during the first
  CUDA-graph capture.** FlashInfer compiles the CUTLASS FP4 GEMMs on first use,
  after the server already holds `MEM_FRACTION` of memory, and ninja defaults
  to one job per core. Twenty-odd `nvcc` on those templates exhaust the ~23 GB
  left, and the kernel kills them. `JIT_JOBS` (default 2) caps the parallelism;
  what did compile is cached, so a rerun only builds the rest, and later boots
  build nothing.
- **`FileNotFoundError: 'ninja'` while capturing CUDA graphs.** FlashInfer's
  JIT runs a bare `ninja`, which lives in the venv's `bin/`; the Docker image
  had its venv active, a plain `python` from the venv does not. The server is
  now started with the venv's `bin/` on `PATH`.
- **Keep the CUDA compiler at the driver's version.** The driver is CUDA 13.0,
  and one of SGLang's dependencies pulls nvcc 13.4 from pip, whose output a
  13.0 driver may refuse. The lock pins 13.0, and the server starts with the host's
  `/usr/local/cuda` (13.0 on DGX OS) first on PATH, as the official image does. A
  `CUDA_HOME is not set` error means neither was found.
- **"DFLASH block size mismatch" at boot is expected.** The draft was trained
  with blocks of 8; any other `DRAFT_TOKENS` logs this warning and works.
- **Offline by default.** `HF_OFFLINE=1` sets `HF_HUB_OFFLINE=1` for the
  server: with local directories nothing should reach the Hub, and on the
  Docker build SGLang's early speculative-algorithm probe did look the draft
  up there. If a boot fails asking for the network, that lookup is back; set
  `HF_OFFLINE=0` to let it through.
- **5 GDN slots per request, not 4.** DFlash2's verify needs an extra under
  `--mamba-radix-cache-strategy extra_buffer`. Sized on 4, a pool meant for 16
  lands at 12. `MAX_RUNNING` does the ×5 for you.
- **Boot-to-boot variance is ~8% on single-stream**, against <2% run-to-run
  within one server instance. Size A/B deltas against 8%, and re-measure on a
  fresh boot before believing a small win.
- **Greedy is not bitwise deterministic.** Temperature 0 still flips 2–3
  HumanEval problems between runs. Don't read a sub-2% delta as a regression.
- **Thinking is on by default**, and a small `max_tokens` returns empty
  `content` with everything in `reasoning_content`. Always pair a token cap with
  a `finish_reason` check: truncation otherwise reads as a quality regression.
  That mistake made a 97.0% run score 90.9%.
- **Count `completion_tokens`, not stream events.** DFlash2 emits ~3.75 tokens
  per event; event-counting inflates throughput ~4×.
- **The draft has two names.** The SGLang cookbook uses
  `incoai/Qwen3.8-27B-DFlash2`, a mirror of `z-lab/Qwen3.8-27B-DFlash2`. The
  revision pin is z-lab's.

## Layout

```
serve.sh       the launcher: machine knobs, profile choice; also `install` and `manifest`
models/        one profile per model: qwen3.8-27b.sh (this README), its
               variants -single, -longctx, -throughput and -dspark,
               gemma4-31b.sh, qwen3.8-flash-next.sh (+ -abliterated),
               ornith-1.5-35b.sh, qwen4-35b.sh (SGLang 1.0.1)
patches/       gb10_ple_mmap.py (+ its kernel): Flash-Next's n-gram table read
               in place · gb10_marlin_lean.py: leaner Marlin repack at load ·
               gb10_fp8_side.py: BF16 side layers and lm_heads to FP8 Marlin ·
               gb10_skinny.py (+ its kernel): few-row BF16 GEMM for routers ·
               gb10_fp8_hc.py (+ its kernel): FP8 hyper-connection mix ·
               gb10_mtp_fp4.py: torch NVFP4 quantizer for MTP_EXPERTS=fp4 ·
               gb10_fp8_prefill.py (+ its kernel): FP8 W8A8 prefill for Marlin layers ·
               bench_sglang_gb10_gpu.py: GPU bench of the HC mix and side layers ·
               gb10_nvfp4_scales.py: per-shard NVFP4 scales on Marlin ·
               gb10_tool_fences.py: tool-call markers in code blocks stay text (qwen3_coder) ·
               gb10_qwen4.py: Qwen4's LoRA dims, the text <image> not an image ·
               gb10_muse_embed.py: Muse's W4A16_NVFP4 embedding on SGLang 1.0.1 (sf-muse capture) ·
               gb10_sf_save.py: SpecForge checkpoints without a host copy of the optimizer (sf-muse) ·
               sitecustomize.py (loads them) · test_*.py (CPU)
scripts/       00-check-host · 01-install · serve-sglang · install-service · host-tuning (+ test-host-tuning)
               mem-prep (+ test-mem-prep): memory before a start, no copies beside GPU work
               test-qwen4-profile: models/qwen4-35b.sh against stubs
               mem-watch: a line a minute on what holds the memory (for earlyoom kills)
               build-manifest · lib/config.sh (shared defaults)
requirements/  one lock per SGLang version (sglang-<ver>-<arch>-py<py>.txt) · constraints-cuda130.txt
TODO.md        open work: what is known, what decides it
bench/         common.py · perf.py · longctx.py · profile_decode.py (GPU time per kernel group; --prefill N) · lora_check.py (LoRA adapters: routing, answers, speed) · kl_check.py (an adapter's KL to the stock model on neutral text, top-1 agreement) · draft_vocab.py (a draft-vocabulary list from the served model's answers) · needle.py (facts hidden at depths of a long prompt: KV precision at length) · think_budget.py (per-request thinking budgets kept or not)
               consistency.py (tool-call examples, greedy determinism, prefix-cache hits) · answers.py
results/       RESULTS.md: all measurements (Docker build)
               BUILD-MANIFEST.md: the build behind them
               REPRODUCTION.md: an independent run
               runs/: saved benchmark output (gitignored)
docs/          muse-glimmer.md: Muse Glimmer 1.5 handbook (Russian): model, memory, measurements, training manual, questions
               muse-plan.md: Muse work plan and the hooks pilot's observations (Russian)
               qwen4-35b.md: Qwen4-35B-A3B handbook (Russian): model, defaults and why, measurements, manual, systemd service
               cache-transfer.md: move the weights to a new machine, offline
               gpu-file-reads.md: a kernel reading a file in place (the PLE table): why prefill
               varied, how to measure it, the CPU-gather fix, a checklist for new integrations
```

The benchmarks read `GB10_BASE_URL` (API root including `/v1`, default
`http://127.0.0.1:8888/v1`), `GB10_MODEL` and `GB10_API_KEY` from the
environment; nothing is baked in. The same command measures any
OpenAI-compatible server, one model and endpoint per run:

```bash
python3 bench/perf.py
GB10_BASE_URL=http://other-box:8000/v1 GB10_MODEL=default python3 bench/perf.py --levels 1 8 16
```

Without `GB10_MODEL` the model is read from `/v1/models`. Engine metrics (queue
time, KV usage, accept length, cached tokens) come from `GB10_METRICS_URL`,
default `<server>/metrics`; the server is started with them enabled. Behind a gateway, point it
at the engine.

`perf.py` takes `--levels`, `--prefill`, `--only <section> [...]` and `--no-warmup`;
section 2b (`decode-ru`) decodes Russian prose next to section 2's code.
Section 5 (`--only interference`, `--interference-prompt 32000`,
`--interference-streams 1 4`) starts N long generations, sends one long
unique prompt while they run, and prints their aggregate tok/s before /
during / after its prefill and the longest pause between two chunks of
text: what agents already generating see when another sends a big context.
SGLang runs a ready prefill batch before decode, and with speculative
decoding never mixes the two, so the pause can last the whole prefill
whatever `--chunked-prefill-size` is; `EXTRA_ARGS='--prefill-decode-interval
N'` (N decode rounds after each prefill batch) is the knob to try with it.
Without `--levels` the concurrency sweep follows the server's request cap:
1 2 4 8 16 24 32 up to it, the cap itself, and one burst row at 1.5x the cap
(flagged as queued, left out of the peak). Cap 12 gives 1 2 4 8 12 18.
`longctx.py` takes `--ctx`, `--streams` and `--gen N` (forced generation, a KV
capacity test). See each script's docstring.

`consistency.py` checks what the speed numbers cannot show, after
blazux/qwen3.8-Flash-DGX, which found each of these broken for Qwen3.8 on
vLLM (`--only fence|repeat`, `--lengths 4000 32000`):

1. **Tool-call syntax as text.** With tools offered, the model repeats a
   ```` ```xml ```` block holding a tool call, and a line naming
   `<function=NAME>` mid-sentence, then `DONE`: both must come back as text
   with no tool call, streamed and not; a control must come back as a real
   `get_weather` call. Stock SGLang's `qwen3_coder` parser (0.5.20-0.5.22, the
   same file) takes the example for a call and drops the rest of the answer;
   streamed, any `<function=NAME>` opens one.
   `patches/gb10_tool_fences.py` keeps markers inside a fenced block as text
   and a `<function=` header mid-line as text (CommonMark fences, after
   blazux's patch 13 for vLLM), and is on for every SGLang profile
   (`TOOL_FENCES=1` in `serve.sh`; on an SGLang whose detector differs it
   logs a warning and stays off). `patches/test_gb10_tool_fences.py` runs the
   real detector source (`GB10_SGLANG_SRC`, or the newest `~/spark/venv-sglang-*`)
   stock and patched: 11 cases in five chunkings; the bug cases fail stock
   (`'Here is the format:\n```xml\n'` plus a `get_weather(Berlin)` call),
   every real call comes out the same as stock.
2. **The same greedy request again**: cold, two cache hits, cold again (after
   a cache flush, SGLang `/flush_cache`; on vLLM, whose flush is a dev-mode
   endpoint, with a `cache_salt` of its own: the same tokens, nothing reused),
   at each length (4K and 32K: hybrid models reuse their recurrent state only
   at block boundaries, on vLLM's Flash-Next every 1600 tokens, so ~2K gets no
   hit); the reply text and the first token's top-5 logprobs compared.
   Cold vs cold apart is non-deterministic kernels (vLLM's GB10 top-k in the
   sparse attention dropped candidates); cold vs hit with another first token
   is a wrong state restore (vLLM restored an all-zero Mamba state); a small
   first-token gap with a late fork is numerics. Not run here yet: our
   results note "temperature 0 still flips 2-3 HumanEval problems", put down
   to batching and speculative decoding; this separates the causes.

Every run records what it measured:

- **Server settings.** The header lists the engine's effective settings from
  SGLang's `/get_server_info` (model and draft paths, draft tokens, request
  cap, ...). That catches the "which draft count" trap from the output alone,
  and "which checkpoint" by path; the revision a local directory holds is in
  the server's startup lines and in `./serve.sh manifest`.
- **Saved output.** The full output is saved under `results/runs/`
  (`GB10_RUN_DIR`; set it empty to skip saving).
- **GPU.** When the server is local, peak temperature, lowest SM clock and
  the margin to the GPU's own thermal limit (`temperature.gpu.tlimit`;
  it shrinks faster than the temperature rises, so read the margin, not a
  fixed limit) come from `nvidia-smi` per section or row
  (`GB10_GPU_WATCH=0|1`), and on newer drivers the share of the time held at
  the power cap. A row is flagged within 5 °C of the limit or on a thermal
  slowdown; the power cap alone is how GB10 runs any heavy load, so it is
  shown, not flagged.
- **Engine restarts.** A restart mid-run, detected from
  `process_start_time_seconds`, is flagged too, and such rows are left out of
  the peak.

Record the install next to a run with
`./serve.sh manifest > results/BUILD-MANIFEST-native.md`: installed
versions, whether the venv still matches the lock, cached snapshots, driver,
and the running server's command line.

## Caveats

Throughput figures are code generation at temperature 0 on short prompts.
Long-context behaves very differently: a ~120K-token prompt costs ~95 s before
the first token on NVFP4, ~140 s on FP8 (full prefill curve in
[`results/RESULTS.md`](results/RESULTS.md)). Single machine; treat the ordering
of findings as durable and absolute numbers as indicative, doubly so until the
native build is re-measured.

MIT — see [LICENSE](LICENSE).
