#!/usr/bin/env bash
# SpecForge on one DGX Spark, in the serving image (lmsysorg/sglang:qwen4: its
# SGLang has the hooks SpecForge's capture plugin needs, its torch runs on
# sm_121). One container holds everything: a venv on top of the image's packages
# with SpecForge, the capture plugin and Mooncake; for training also the Mooncake
# store, one SGLang capture server (Qwen4, prefill only, hidden states of layers
# 19/23/27/31/35 into the store) and the trainer.
#
#   ./sf.sh setup                 the venv (once; TRAIN_CACHE/specforge-venv-*)
#   ./sf.sh convert               RadixArk's draft -> TRAIN_CACHE/dflash2/radixark-canonical, checked
#   ./sf.sh prepare [--check 3]   regen.jsonl -> TRAIN_CACHE/dflash2/train-tokens.jsonl
#   ./sf.sh plan [overrides]      SpecForge's resolved plan, nothing started
#   ./sf.sh train [overrides]     the run: RUN=name (default ru-<date>), overrides such as
#                                 data.max_prompts=200 training.save_interval=20
#   ./sf.sh metrics [RUN] [--all] the run's training metrics as a table (SpecForge prints none)
#   ./sf.sh export CKPT OUT       a checkpoint of the run -> SGLang's layout (serve with DRAFT_DIR=OUT)
#   ./sf.sh shell                 a shell in the container, the venv active
#
# Knobs: CAPTURE_MEM (the capture server's --mem-fraction-static, default 0.60:
# Qwen4 FP8's weights alone need 0.54 of the box, the trainer gets the rest),
# CONFIG (default qwen4-dflash2-ru.yaml here), RUN, MODEL_DIR / WEIGHTS as in
# ../../../sglang-qwen4/config.sh (FP8 by default). Needs the whole box: refuses
# next to a model server. Logs: TRAIN_CACHE/dflash2/runs/RUN/logs/.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/../../../sglang-qwen4/config.sh"
TRAIN_CACHE="${TRAIN_CACHE:-$HOME/.cache/gb10-train}"
SF_COMMIT="${SF_COMMIT:-daeb05c5538010166febac668a4d0370effa4599}"
CAPTURE_MEM="${CAPTURE_MEM:-0.60}"
CONFIG="${CONFIG:-$HERE/qwen4-dflash2-ru.yaml}"
RUN="${RUN:-ru-$(date +%Y%m%d-%H%M)}"
# SpecForge claims the control path and the consumer's state (SQLite) for one attempt and refuses
# them again ("has artifacts from an existing attempt"): each start gets its own; checkpoints
# (output_dir, resumable) and the data cache stay the run's
ATTEMPT="${ATTEMPT:-$(date +%Y%m%d-%H%M%S)}"
D="$TRAIN_CACHE/dflash2"
[ $# -ge 1 ] || { sed -n "2,24p" "$0" >&2; exit 2; }
cmd="$1"; shift

need_docker
ref="$(image_ref)"
docker image inspect "$ref" >/dev/null 2>&1 || { echo "container $ref not here: run ../../../sglang-qwen4/pull.sh" >&2; exit 1; }
if [ "$cmd" = train ]; then
  [ -f "$MODEL_DIR/config.json" ] || { echo "no checkpoint at $MODEL_DIR" >&2; exit 1; }
  for c in $(docker ps --format '{{.Names}}'); do
    case "$c" in gb10-*|qwen38-flash*|tfv41-*|glm53-*)
      echo "container $c runs: training needs the whole box, stop it first" >&2; exit 1 ;;
    esac
  done
  "$HERE/../../../scripts/mem-prep.sh" "$([ "$MEM_PREP" = 1 ] && echo prep || echo status)" || true
fi
mkdir -p "$D/runs"
REPO_ROOT="$(cd "$HERE/../../../.." && pwd)"

# Inside the container. The venv keeps the image's torch, triton, transformers and
# SGLang (pinned by a constraints file from the image's own list); SpecForge and
# the plugin come without their dependencies (SpecForge pins torch 2.14.1 and
# transformers 5.19.0, the image has its own), the rest of SpecForge's
# dependencies normally. Mooncake only if the image has none.
inner='set -euo pipefail
V=$TRAIN_CACHE/specforge-venv-${SF_COMMIT:0:8}
SF_URL=https://github.com/sgl-project/SpecForge/archive/$SF_COMMIT.tar.gz
setup() {
  [ -f "$V/.done" ] && return 0
  echo "setup   $V (SpecForge ${SF_COMMIT:0:8}, its capture plugin, Mooncake)"
  rm -rf "$V"; python3 -m venv --system-site-packages "$V"
  # The image s python3 is itself a venv (/opt/sglang), whose packages a venv made
  # from it does not see (--system-site-packages reaches the base interpreter
  # only). A .pth adds its package directories after the venv s own, as site
  # directories, so their own .pth files (SGLang is an editable install) work too.
  sp=$("$V/bin/python" -c "import sysconfig; print(sysconfig.get_paths()[\"purelib\"])")
  python3 -c "import sys; print(\"import site; \" + \"; \".join(\"site.addsitedir(%r)\" % p for p in sys.path if p.endswith(\"-packages\")))" > "$sp/zz-gb10-image.pth"
  echo "image   $(command -v python3): $(cat "$sp/zz-gb10-image.pth")"
  "$V/bin/python" -c "import sglang; print(\"venv    sees sglang\", sglang.__version__, \"at\", sglang.__file__)"
  "$V/bin/python" -c "import torch, sys; print(\"venv    sees torch\", torch.__version__, \"at\", torch.__file__)"
  python3 -m pip list --format=freeze 2>/dev/null | grep -iE "^(torch|triton|transformers|tokenizers|huggingface[-_]hub|safetensors|numpy|sglang|flashinfer[-_a-z0-9]*|sgl[-_]kernel)==" > "$V/constraints.txt" || true
  echo "keeps   $(tr "\n" " " < "$V/constraints.txt")"
  "$V/bin/pip" install -q -c "$V/constraints.txt" datasets accelerate "click>=8.0" \
    openai-harmony pydantic psutil pyyaml requests tensorboard yunchang tqdm wandb
  # liger needs only torch and triton, both the image s
  "$V/bin/pip" install -q --no-deps "liger-kernel>=0.8.3,<0.9"
  "$V/bin/python" -c "import mooncake.store" 2>/dev/null && command -v mooncake_master >/dev/null \
    || "$V/bin/pip" install -q -c "$V/constraints.txt" mooncake-transfer-engine-cuda13
  "$V/bin/pip" install -q --no-deps "specforge @ $SF_URL" \
    "specforge-sglang-capture @ $SF_URL#subdirectory=plugins/sglang-spec-capture"
  "$V/bin/python" - <<"EOF"
import importlib, shutil, torch, transformers, sglang
for m in ("specforge", "specforge_sglang_capture", "mooncake.store", "liger_kernel",
          "sglang.srt.model_executor.forward_observer", "sglang.srt.managers.deferred_output"):
    importlib.import_module(m)
from sglang.srt.managers.deferred_output import ResponseCompletion  # the plugin needs the completion protocol
mm = shutil.which("mooncake_master") or "MISSING"
print(f"check   torch {torch.__version__}, transformers {transformers.__version__}, sglang {sglang.__version__}; "
      f"specforge, plugin, mooncake import; mooncake_master {mm}")
EOF
  command -v mooncake_master >/dev/null || [ -x "$V/bin/mooncake_master" ] || { echo "no mooncake_master" >&2; exit 1; }
  touch "$V/.done"
}
setup
export PATH=$V/bin:$PATH VIRTUAL_ENV=$V
cd "$HERE"
overrides=(model.target_model_path=$MODEL_DIR draft=$HERE/qwen4-35b-a3b-dflash2.yaml
  initialization.checkpoint=$D/radixark-canonical data.prompts_path=$D/train-tokens.jsonl
  output_dir=$D/runs/$RUN data.cache_dir=$D/runs/$RUN/cache run_id=qwen4-dflash2-$RUN
  deployment.disaggregated.control_dir=$D/runs/$RUN/attempt-$ATTEMPT/control
  deployment.disaggregated.consumer_state_dir=$D/runs/$RUN/attempt-$ATTEMPT/consumer-state)
case "$CMD" in
  setup) ;;
  shell) exec bash ;;
  convert) exec python convert_draft.py --target "$MODEL_DIR" --out "$D/radixark-canonical" "$@" ;;
  prepare) exec python prepare.py --model "$MODEL_DIR" "$@" ;;
  plan) exec specforge train -c "$CONFIG" --plan "${overrides[@]}" "$@" ;;
  export) exec specforge export --checkpoint "$1" --converter sglang --output-dir "$2" ;;
  metrics) exec python metrics.py "$@" ;;
  train)
    [ -d "$D/radixark-canonical" ] || { echo "no $D/radixark-canonical: ./sf.sh convert" >&2; exit 1; }
    [ -f "$D/train-tokens.jsonl" ] || { echo "no $D/train-tokens.jsonl: ./sf.sh prepare" >&2; exit 1; }
    L=$D/runs/$RUN/logs; mkdir -p "$L"
    export MOONCAKE_LOCAL_HOSTNAME=127.0.0.1 MC_TCP_BIND_ADDRESS=127.0.0.1 MOONCAKE_PROTOCOL=tcp
    pids=()
    cleanup() { for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done; wait 2>/dev/null || true; }
    trap cleanup EXIT INT TERM
    mm=$(command -v mooncake_master || echo "$V/bin/mooncake_master")
    "$mm" --enable_http_metadata_server=true --http_metadata_server_host=127.0.0.1 --rpc_port=35551 \
      --http_metadata_server_port=35880 --metrics_port=35903 --default_kv_lease_ttl=10000 > "$L/mooncake.log" 2>&1 &
    pids+=($!)
    echo "store   mooncake_master on 127.0.0.1:35551 (log $L/mooncake.log)"
    SPECFORGE_SPEC_CAPTURE=1 MOONCAKE_MASTER_SERVER_ADDR=127.0.0.1:35551 \
    MOONCAKE_METADATA_SERVER=http://127.0.0.1:35880/metadata \
    MOONCAKE_GLOBAL_SEGMENT_SIZE=$((8 << 30)) MOONCAKE_LOCAL_BUFFER_SIZE=$((512 << 20)) SGLANG_SPEC_CAPTURE_GPU_PUT=0 \
    python -m sglang.launch_server --model-path "$MODEL_DIR" --trust-remote-code --skip-tokenizer-init \
      --tp-size 1 --host 127.0.0.1 --port 30500 \
      --enable-return-aux-hidden-states --return-hidden-states-mode full --speculative-algorithm DFLASH \
      --return-aux-hidden-state-layer-ids 19 23 27 31 35 \
      --chunked-prefill-size -1 --disable-radix-cache --context-length 4103 --max-running-requests 16 \
      --mem-fraction-static "$CAPTURE_MEM" --kv-cache-dtype bf16 --qsa-indexer-dtype fp8_e4m3 \
      --linear-attn-prefill-backend flashinfer --mamba-ssm-dtype bfloat16 > "$L/capture.log" 2>&1 &
    pids+=($!)
    echo "capture SGLang on 127.0.0.1:30500, mem $CAPTURE_MEM (log $L/capture.log)"
    for i in $(seq 1 180); do
      curl -sf http://127.0.0.1:30500/health >/dev/null 2>&1 && break
      for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null || { echo "a service died; tail of the logs:" >&2; tail -n 30 "$L"/*.log >&2; exit 1; }; done
      sleep 5
    done
    curl -sf http://127.0.0.1:30500/health >/dev/null || { echo "capture server not up after 15 min" >&2; tail -n 30 "$L/capture.log" >&2; exit 1; }
    curl -s http://127.0.0.1:30500/server_info | python -c "import json,sys; s=json.load(sys.stdin).get(\"internal_states\") or [{}]; print(\"capture\", {k: v for k, v in s[0].items() if k.startswith(\"spec_capture\")})"
    echo "train   $CONFIG, run $RUN -> $D/runs/$RUN"
    specforge train -c "$CONFIG" --role both "${overrides[@]}" "$@"
    ;;
  *) echo "unknown command $CMD" >&2; exit 2 ;;
esac'

# the training container has the fixed name (the box check looks for it); the
# others (metrics, export, ...) run beside it under their own
name=gb10-specforge; [ "$cmd" = train ] || name="gb10-specforge-$cmd-$$"
args=(
  --rm --init --name "$name"
  --gpus all --ipc host --network host --shm-size 16g
  --ulimit memlock=-1 --ulimit stack=67108864
  -v "$MODEL_DIR:$MODEL_DIR:ro"
  -v "$REPO_ROOT:$REPO_ROOT:ro"
  -v "$TRAIN_CACHE:$TRAIN_CACHE"
  -e "TRAIN_CACHE=$TRAIN_CACHE" -e "MODEL_DIR=$MODEL_DIR" -e "HERE=$HERE" -e "D=$D" -e "RUN=$RUN"
  -e "CONFIG=$CONFIG" -e "CAPTURE_MEM=$CAPTURE_MEM" -e "SF_COMMIT=$SF_COMMIT" -e "CMD=$cmd"
  -e "HF_HOME=$TRAIN_CACHE/hf" -e "TRITON_CACHE_DIR=$TRAIN_CACHE/triton" -e PYTHONUNBUFFERED=1
  -w "$HERE" --entrypoint bash
)
case "$CONFIG" in "$REPO_ROOT"/*|"$TRAIN_CACHE"/*) ;; *) args+=(-v "$(dirname "$CONFIG"):$(dirname "$CONFIG"):ro") ;; esac
[ -t 0 ] && [ -t 1 ] && args+=(-it)
mkdir -p "$D/runs/logs"
log="$D/runs/logs/$cmd-$(date +%Y%m%dT%H%M%S).log"
echo "image   $ref"
echo "model   $MODEL_DIR ($WEIGHTS)"
echo "log     $log"
docker run "${args[@]}" "$ref" -c "$inner" bash "$@" 2>&1 | tee "$log"
exit "${PIPESTATUS[0]}"
