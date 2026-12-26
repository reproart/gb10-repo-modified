#!/usr/bin/env bash
# SpecForge for Muse Glimmer 1.5's DFlash-2 draft on one DGX Spark, natively (no Docker): SGLang
# 1.0.1 serves Muse, knows its DFlash-2 draft and has the hooks SpecForge's capture plugin needs
# (forward_observer, defer_response with ResponseCompletion). Its venv is the one
# ../../../models/qwen4-35b.sh installs (./serve.sh qwen4-35b install); SpecForge, the plugin and
# Mooncake go in a venv of their own on top of it. The plan: ../../../docs/muse-plan.md §2.
#
#   ./sf-muse.sh setup                the venv (once; TRAIN_CACHE/specforge-muse-venv-*)
#   ./sf-muse.sh view                 the target view SpecForge binds (embedding and head of the
#                                     NVFP4 checkpoint in BF16, no logit cap; ~5 GiB)
#   ./sf-muse.sh convert              Meta's draft -> TRAIN_CACHE/dflash2/muse-canonical, checked
#                                     (once: again it says so; --force converts again)
#   ./sf-muse.sh prepare [--check 3]  regen-muse.jsonl -> TRAIN_CACHE/dflash2/train-tokens-muse.jsonl
#   ./sf-muse.sh plan [overrides]     SpecForge's resolved plan, nothing started
#   ./sf-muse.sh train [overrides]    the run: RUN=name (default muse-ru-<date>); a smoke run:
#                                     RUN=smoke ./sf-muse.sh train data.max_prompts=32 training.save_interval=1
#   ./sf-muse.sh metrics [RUN]        the run's training metrics (SpecForge prints none)
#   ./sf-muse.sh export CKPT OUT      a checkpoint -> the serving layout with Meta's layer numbering
#                                     (DRAFT_DIR=OUT in ../../../vllm-muse-glimmer/)
#   ./sf-muse.sh shell                a shell with the venv active
#
# What differs from sf.sh (Qwen4, in its Docker image), each for a reason:
# - The capture server runs Muse's NVFP4 checkpoint (MODEL_DIR: the numbers it serves with),
#   asked for layers 2 14 26 38 50: SGLang captures layer inputs, Meta's config numbers layer
#   outputs 1 13 25 37 49 (muse-glimmer-dflash2.yaml). SpecForge asks for the preset's ids and
#   checks it got them. It runs with ../../../patches/gb10_muse_embed.py (GB10_MUSE_EMBED=1):
#   SGLang 1.0.1 hands its NVFP4 embedding method only to "NVFP4" layers, Muse's is W4A16_NVFP4.
# - SpecForge binds the target's embedding and head, which Muse's NVFP4 checkpoint stores in
#   NVFP4 (SpecForge takes unquantized weights only), so its target is a view: those two
#   tables dequantized to BF16 as SGLang serves them, in one file (SpecForge refuses symlinked
#   shards), config.json without final_logit_softcapping (target_view.py says why that is safe).
# - CAPTURE_MEM default 0.2 and --language-model-only (no vision tower): Muse NVFP4's text
#   weights are under 17 GiB and its KV cache is ~53 KB a token (8 x 4103 tokens: ~1.7 GiB);
#   the trainer of a 2.77B draft needs the rest (the second smoke run, at 0.25, left 0.2 GiB
#   free at its lowest).
#
# Knobs: CAPTURE_MEM, CONFIG (muse-dflash2-ru.yaml), RUN, SGLANG_VENV (the SGLang 1.0.1 venv,
# default $GB10_WORKDIR/venv-sglang-1.0.1), MODEL_DIR / DRAFT_DIR as in
# ../../../vllm-muse-glimmer/config.sh, MIN_SEQUENCES (1000: train refuses fewer unless the run
# passes data.max_prompts), SF_DRY_RUN=1 (print the train commands, start nothing).
# Needs the whole box for train: refuses next to a model server. Logs: TRAIN_CACHE/dflash2/runs/RUN/logs/.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/../../../vllm-muse-glimmer/config.sh"
TRAIN_CACHE="${TRAIN_CACHE:-$HOME/.cache/gb10-train}"
GB10_WORKDIR="${GB10_WORKDIR:-$HOME/spark}"
SGLANG_VENV="${SGLANG_VENV:-$GB10_WORKDIR/venv-sglang-1.0.1}"
SF_COMMIT="${SF_COMMIT:-daeb05c5538010166febac668a4d0370effa4599}"
CAPTURE_MEM="${CAPTURE_MEM:-0.2}"
CONFIG="${CONFIG:-$HERE/muse-dflash2-ru.yaml}"
RUN="${RUN:-muse-ru-$(date +%Y%m%d-%H%M)}"
# SpecForge claims the control path and the consumer's state (SQLite) for one attempt and refuses
# them again ("has artifacts from an existing attempt"): each start gets its own; checkpoints
# (output_dir, resumable) and the data cache stay the run's
ATTEMPT="${ATTEMPT:-$(date +%Y%m%d-%H%M%S)}"
SF_DRY_RUN="${SF_DRY_RUN:-0}"
CAPTURE_LAYERS="2 14 26 38 50"
D="$TRAIN_CACHE/dflash2"
V="$TRAIN_CACHE/specforge-muse-venv-${SF_COMMIT:0:8}"
VIEW="$D/muse-target-view"
CANON="$D/muse-canonical"
TOKENS="$D/train-tokens-muse.jsonl"
[ $# -ge 1 ] || { sed -n "2,21p" "$0" >&2; exit 2; }
cmd="$1"; shift
mkdir -p "$D/runs"

[ -x "$SGLANG_VENV/bin/python" ] || {
  echo "no SGLang venv at $SGLANG_VENV: cd ../../.. && ./serve.sh qwen4-35b install (or set SGLANG_VENV)" >&2; exit 1; }

setup() {
  [ -f "$V/.done" ] && return 0
  echo "setup   $V (SpecForge ${SF_COMMIT:0:8}, its capture plugin, Mooncake) over $SGLANG_VENV"
  python3 -c "import shutil, sys; shutil.rmtree(sys.argv[1], ignore_errors=True)" "$V"
  "$SGLANG_VENV/bin/python" -m venv "$V"
  # the SGLang venv's packages after ours, as site directories (its own .pth files work too)
  local sp
  sp=$("$V/bin/python" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
  "$SGLANG_VENV/bin/python" -c "import sys; print('import site; ' + '; '.join('site.addsitedir(%r)' % p for p in sys.path if p.endswith('-packages')))" > "$sp/zz-gb10-sglang.pth"
  "$V/bin/python" -c "import sglang, torch; print('venv    sees sglang', sglang.__version__, 'torch', torch.__version__)"
  "$SGLANG_VENV/bin/python" -m pip list --format=freeze 2>/dev/null \
    | grep -iE "^(torch|triton|transformers|tokenizers|huggingface[-_]hub|safetensors|numpy|sglang|flashinfer[-_a-z0-9]*|sgl[-_]kernel|sglang[-_]kernel)==" > "$V/constraints.txt" || true
  echo "keeps   $(tr "\n" " " < "$V/constraints.txt")"
  "$V/bin/python" -m pip install -q -U pip
  "$V/bin/pip" install -q -c "$V/constraints.txt" datasets accelerate "click>=8.0" \
    openai-harmony pydantic psutil pyyaml requests tensorboard yunchang tqdm wandb
  "$V/bin/pip" install -q --no-deps "liger-kernel>=0.8.3,<0.9"
  "$V/bin/python" -c "import mooncake.store" 2>/dev/null && command -v mooncake_master >/dev/null \
    || "$V/bin/pip" install -q -c "$V/constraints.txt" mooncake-transfer-engine-cuda13
  local url="https://github.com/sgl-project/SpecForge/archive/$SF_COMMIT.tar.gz"
  "$V/bin/pip" install -q --no-deps "specforge @ $url" "specforge-sglang-capture @ $url#subdirectory=plugins/sglang-spec-capture"
  "$V/bin/python" - <<'EOF'
import importlib, shutil, torch, transformers, sglang
for m in ("specforge", "specforge_sglang_capture", "mooncake.store", "liger_kernel",
          "sglang.srt.model_executor.forward_observer", "sglang.srt.managers.deferred_output"):
    importlib.import_module(m)
from sglang.srt.managers.deferred_output import ResponseCompletion  # noqa: F401 - the plugin needs it
print(f"check   torch {torch.__version__}, transformers {transformers.__version__}, sglang {sglang.__version__}; "
      f"specforge, plugin, mooncake import; mooncake_master {shutil.which('mooncake_master') or 'in the venv'}")
EOF
  command -v mooncake_master >/dev/null || [ -x "$V/bin/mooncake_master" ] || { echo "no mooncake_master" >&2; exit 1; }
  touch "$V/.done"
}

overrides=(model.target_model_path="$VIEW" draft="$HERE/muse-glimmer-dflash2.yaml"
  initialization.checkpoint="$CANON" data.prompts_path="$TOKENS"
  output_dir="$D/runs/$RUN" data.cache_dir="$D/runs/$RUN/cache" run_id="muse-dflash2-$RUN"
  deployment.disaggregated.control_dir="$D/runs/$RUN/attempt-$ATTEMPT/control"
  deployment.disaggregated.consumer_state_dir="$D/runs/$RUN/attempt-$ATTEMPT/consumer-state")

if [ "$cmd" != setup ] && [ "$SF_DRY_RUN" != 1 ]; then setup; fi
export PATH="$V/bin:$PATH" VIRTUAL_ENV="$V" PYTHONUNBUFFERED=1 HF_HOME="${HF_HOME:-$TRAIN_CACHE/hf}"
cd "$HERE"
case "$cmd" in
  setup) setup ;;
  shell) exec bash ;;
  view)
    [ -f "$MODEL_DIR/config.json" ] || { echo "no checkpoint at $MODEL_DIR: ../../../vllm-muse-glimmer/fetch.sh model" >&2; exit 1; }
    exec python target_view.py "$MODEL_DIR" "$VIEW" ;;  # says so when the view is current
  convert)
    [ -d "$VIEW" ] || { echo "no $VIEW: ./sf-muse.sh view" >&2; exit 1; }
    [ -f "$DRAFT_DIR/config.json" ] || { echo "no draft at $DRAFT_DIR: ../../../vllm-muse-glimmer/fetch.sh" >&2; exit 1; }
    exec python convert_draft.py --muse --target "$VIEW" --draft "$DRAFT_DIR" --out "$CANON" "$@" ;;
  prepare) exec python prepare.py --target muse --model "$MODEL_DIR" "$@" ;;
  plan) exec specforge train -c "$CONFIG" --plan "${overrides[@]}" "$@" ;;
  export) [ $# -eq 2 ] || { echo "usage: $0 export CKPT OUT" >&2; exit 2; }
    exec python muse_export.py "$1" "$2" --meta-config "$DRAFT_DIR/config.json" ;;
  metrics) D="$D" exec python metrics.py "$@" ;;
  train)
    for need in "$VIEW/model.safetensors:./sf-muse.sh view" "$CANON:./sf-muse.sh convert" "$TOKENS:./sf-muse.sh prepare"; do
      [ -e "${need%%:*}" ] || { echo "no ${need%%:*}: ${need#*:}" >&2; exit 1; }
    done
    # a view of the first version (all shards symlinked, which SpecForge refuses) is rebuilt by view
    [ -L "$VIEW/model.safetensors" ] && { echo "$VIEW is an old view: ./sf-muse.sh view" >&2; exit 1; }
    # tokens made before the regeneration they come from (the first full run trained on a 50-prompt
    # trial's): prepare again
    if [ "$D/regen-muse.jsonl" -nt "$TOKENS" ]; then
      echo "$D/regen-muse.jsonl is newer than $TOKENS: ./sf-muse.sh prepare" >&2; exit 1
    fi
    # a full run on a handful of sequences is a mistake (the first two full runs trained on the
    # 50-prompt trial): refused unless the run limits its prompts itself (a smoke run)
    n_seq=$(wc -l < "$TOKENS")
    if [ "$n_seq" -lt "${MIN_SEQUENCES:-1000}" ] && [[ " $* " != *" data.max_prompts="* ]]; then
      echo "only $n_seq sequences in $TOKENS (a trial's?): regenerate.py --limit 8000, then ./sf-muse.sh prepare" >&2
      echo "  (a smoke run passes data.max_prompts=N; MIN_SEQUENCES=0 skips this check)" >&2
      exit 1
    fi
    [ -f "$MODEL_DIR/config.json" ] || { echo "no checkpoint at $MODEL_DIR" >&2; exit 1; }
    if [ "$SF_DRY_RUN" != 1 ]; then
      for c in $(docker ps --format '{{.Names}}' 2>/dev/null); do
        case "$c" in gb10-*|qwen38-flash*|tfv41-*|glm53-*) echo "container $c runs: training needs the whole box, stop it first" >&2; exit 1 ;; esac
      done
      if pgrep -f "sglang.launch_server|vllm serve" >/dev/null 2>&1; then
        echo "a model server runs: training needs the whole box, stop it first" >&2; exit 1
      fi
      "$HERE/../../../scripts/mem-prep.sh" "$([ "$MEM_PREP" = 1 ] && echo prep || echo status)" || true
    fi
    L="$D/runs/$RUN/logs"; mkdir -p "$L"
    mm=$(command -v mooncake_master || echo "$V/bin/mooncake_master")
    master=("$mm" --enable_http_metadata_server=true --http_metadata_server_host=127.0.0.1 --rpc_port=35551
      --http_metadata_server_port=35880 --metrics_port=35903 --default_kv_lease_ttl=10000)
    # shellcheck disable=SC2206  # the layer ids are words on purpose
    # GB10_MUSE_EMBED: SGLang 1.0.1 builds Muse's W4A16_NVFP4 embedding in BF16 and cannot load it
    # (../../../patches/gb10_muse_embed.py)
    patches="$(cd "$HERE/../../../patches" && pwd)"
    # As serve-sglang.sh: the venvs' bin/ on PATH (SGLang's JIT runs a bare `ninja`, which the SGLang
    # venv carries), CUDA_HOME for nvcc, MAX_JOBS for ninja's -j (JIT_JOBS, default 2)
    cuda="${CUDA_HOME:-}"
    if [ -z "$cuda" ] && [ -x /usr/local/cuda/bin/nvcc ]; then cuda=/usr/local/cuda; fi
    capture=(env "PATH=$V/bin:$SGLANG_VENV/bin${cuda:+:$cuda/bin}:$PATH" ${cuda:+"CUDA_HOME=$cuda"}
      "MAX_JOBS=${JIT_JOBS:-${MAX_JOBS:-2}}" PYTHONUNBUFFERED=1
      "PYTHONPATH=$patches${PYTHONPATH:+:$PYTHONPATH}" GB10_MUSE_EMBED=1
      "$V/bin/python" -m sglang.launch_server --model-path "$MODEL_DIR" --skip-tokenizer-init
      --tp-size 1 --host 127.0.0.1 --port 30500
      --enable-return-aux-hidden-states --return-hidden-states-mode full --speculative-algorithm DFLASH
      --return-aux-hidden-state-layer-ids $CAPTURE_LAYERS
      --chunked-prefill-size -1 --disable-radix-cache --context-length 4103 --max-running-requests 8
      --language-model-only
      --mem-fraction-static "$CAPTURE_MEM" --kv-cache-dtype bf16)
    # GB10_SF_SAVE: a checkpoint without SpecForge's host copy of the optimizer state, a second ~33 GB
    # in the same memory on a GB10 (../../../patches/gb10_sf_save.py; the first smoke run died so)
    trainer=(env "PYTHONPATH=$patches${PYTHONPATH:+:$PYTHONPATH}" GB10_SF_SAVE=1
      specforge train -c "$CONFIG" --role both "${overrides[@]}" "$@")
    if [ "$SF_DRY_RUN" = 1 ]; then
      printf 'master  %s\n' "${master[*]}"; printf 'capture %s\n' "${capture[*]}"; printf 'train   %s\n' "${trainer[*]}"
      exit 0
    fi
    export MOONCAKE_LOCAL_HOSTNAME=127.0.0.1 MC_TCP_BIND_ADDRESS=127.0.0.1 MOONCAKE_PROTOCOL=tcp
    pids=()
    cleanup() {
      for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done; wait 2>/dev/null || true
      if [ -s "$L/mem.log" ]; then
        sort -k3 -n "$L/mem.log" | head -1 | awk -v f="$L/mem.log" '{print "memory  lowest available " $3 " GiB at " $1 " (" f ")"}'
      fi
    }
    trap cleanup EXIT INT TERM
    "${master[@]}" > "$L/mooncake.log" 2>&1 &
    pids+=($!)
    echo "store   mooncake_master on 127.0.0.1:35551 (log $L/mooncake.log)"
    SPECFORGE_SPEC_CAPTURE=1 MOONCAKE_MASTER_SERVER_ADDR=127.0.0.1:35551 \
    MOONCAKE_METADATA_SERVER=http://127.0.0.1:35880/metadata \
    MOONCAKE_GLOBAL_SEGMENT_SIZE=$((12 << 30)) MOONCAKE_LOCAL_BUFFER_SIZE=$((512 << 20)) SGLANG_SPEC_CAPTURE_GPU_PUT=0 \
      "${capture[@]}" > "$L/capture.log" 2>&1 &
    pids+=($!)
    echo "capture SGLang 1.0.1, Muse NVFP4 on 127.0.0.1:30500, layers $CAPTURE_LAYERS, mem $CAPTURE_MEM (log $L/capture.log)"
    for _ in $(seq 1 180); do
      curl -sf http://127.0.0.1:30500/health >/dev/null 2>&1 && break
      for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null || { echo "a service died; tail of the logs:" >&2; tail -n 30 "$L"/*.log >&2; exit 1; }; done
      sleep 5
    done
    curl -sf http://127.0.0.1:30500/health >/dev/null || { echo "capture server not up after 15 min" >&2; tail -n 30 "$L/capture.log" >&2; exit 1; }
    curl -s http://127.0.0.1:30500/server_info | python -c "import json,sys; s=json.load(sys.stdin).get('internal_states') or [{}]; print('capture', {k: v for k, v in s[0].items() if k.startswith('spec_capture')})"
    # available memory every 10 s: what a step and a checkpoint leave (the box shares it with the GPU)
    while :; do
      awk -v t="$(date +%T)" '/^MemAvailable/ {printf "%s avail %.1f GiB\n", t, $2 / 1048576}' /proc/meminfo
      sleep 10
    done > "$L/mem.log" 2>/dev/null &
    pids+=($!)
    echo "memory  $L/mem.log every 10 s"
    echo "data    $n_seq sequences ($TOKENS)"
    echo "train   $CONFIG, run $RUN -> $D/runs/$RUN"
    "${trainer[@]}" 2>&1 | tee "$L/train.log"
    ;;
  *) echo "unknown command $cmd" >&2; exit 2 ;;
esac
