#!/usr/bin/env bash
# Run a training script of this directory in the serving image
# (lmsysorg/sglang:qwen4, pinned by ../sglang-qwen4/image.lock): its PyTorch and
# Triton already run on sm_121. On top, once, a venv in TRAIN_CACHE with
# transformers 5.26.0 (qwen4_moe; FP8 layers / experts with an input backward),
# peft, kernels (the finegrained-fp8 Triton kernel, fetched from the Hugging Face
# Hub at the first FP8 matmul) and flash-linear-attention (GDN with a backward).
#
#   ./run.sh sft.py --data /path/data.jsonl --name trunk     see sft.py
#   ./run.sh qwen4_lora_probe.py probe ...                   (probe.sh does this)
#
# Mounted: the checkpoint (read-only), this repository (read-only, at its own
# path), TRAIN_CACHE (read-write: runs/, logs/, the venv) and MOUNTS (space-
# separated directories, read-write). The script starts in the current
# directory when it is in one of those (relative paths work), else in
# TRAIN_CACHE. MODEL_DIR / WEIGHTS as in ../sglang-qwen4/config.sh.
# Needs the whole box: refuses next to a model server. One log per run in
# LOG_DIR (default TRAIN_CACHE/logs), LOG_NAME.log pointing at the latest.
set -euo pipefail

TRAIN_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$TRAIN_ROOT/../sglang-qwen4/config.sh"
TRAIN_CACHE="${TRAIN_CACHE:-$HOME/.cache/gb10-train}"
LOG_DIR="${LOG_DIR:-$TRAIN_CACHE/logs}"
MOUNTS="${MOUNTS:-}"
[ $# -ge 1 ] || { sed -n "2,20p" "$0" >&2; exit 2; }
script="$1"; shift
[ -f "$TRAIN_ROOT/$script" ] || { echo "no $script in $TRAIN_ROOT" >&2; exit 2; }
LOG_NAME="${LOG_NAME:-$(basename "${script%.py}")}"
PIP_PKGS="${PIP_PKGS:-transformers==5.26.0 peft==0.22.0 kernels==0.19.1 flash-linear-attention==0.6.1 fla-core==0.6.1}"

need_docker
ref="$(image_ref)"
docker image inspect "$ref" >/dev/null 2>&1 || { echo "container $ref not here: run ../sglang-qwen4/pull.sh" >&2; exit 1; }
[ -f "$MODEL_DIR/config.json" ] || { echo "no checkpoint at $MODEL_DIR" >&2; exit 1; }
for c in $(docker ps --format '{{.Names}}'); do
  case "$c" in gb10-*|qwen38-flash*|tfv41-*|glm53-*)
    echo "container $c runs: training needs the whole box, stop it first" >&2; exit 1 ;;
  esac
done
if pgrep -f "sglang.launch_server" >/dev/null 2>&1; then
  echo "an SGLang server is running: stop it first" >&2; exit 1
fi
"$TRAIN_ROOT/../scripts/mem-prep.sh" "$([ "$MEM_PREP" = 1 ] && echo prep || echo status)" || true
mkdir -p "$TRAIN_CACHE" "$LOG_DIR"
REPO_ROOT="$(cd "$TRAIN_ROOT/../.." && pwd)"

# The packages: a venv on top of the image's own (system site packages: its
# torch / triton stay), kept in TRAIN_CACHE; --target without dependencies if
# the image has no venv module.
setup='set -e
V=$TRAIN_CACHE/venv-$(echo "$PIP_PKGS" | md5sum | cut -c1-8)
if [ ! -x "$V/bin/python" ] && ! { [ -d "$V.target" ] && [ -f "$V.target/.done" ]; }; then
  echo "installing into $V: $PIP_PKGS"
  if python3 -m venv --system-site-packages "$V" 2>/dev/null; then
    "$V/bin/pip" install -q $PIP_PKGS || { rm -rf "$V"; exit 1; }
  else
    rm -rf "$V"
    pip install -q --no-deps --target "$V.target" $PIP_PKGS "huggingface-hub>=2.4,<3" "tokenizers>=0.23.1,<0.24" \
      "safetensors>=0.8" "regex>=2025.10.22" accelerate tomlkit typer
    touch "$V.target/.done"
  fi
fi
if [ -x "$V/bin/python" ]; then PY=$V/bin/python; else PY=python3; export PYTHONPATH=$V.target${PYTHONPATH:+:$PYTHONPATH}; fi
exec $PY "$TRAIN_ROOT/$SCRIPT" "$@"'

args=(
  --rm --init --name gb10-train
  --gpus all --ipc host --network host --shm-size 16g
  --ulimit memlock=-1 --ulimit stack=67108864
  -v "$MODEL_DIR:$MODEL_DIR:ro"
  -v "$REPO_ROOT:$REPO_ROOT:ro"
  -v "$TRAIN_CACHE:$TRAIN_CACHE"
  -e "TRAIN_CACHE=$TRAIN_CACHE" -e "MODEL_DIR=$MODEL_DIR" -e "PIP_PKGS=$PIP_PKGS"
  -e "TRAIN_ROOT=$TRAIN_ROOT" -e "SCRIPT=$script"
  -e "HF_HOME=$TRAIN_CACHE/hf" -e "TRITON_CACHE_DIR=$TRAIN_CACHE/triton" -e PYTHONUNBUFFERED=1
  --entrypoint bash
)
workdir="$TRAIN_CACHE"
# shellcheck disable=SC2086  # MOUNTS is a list of directories
for m in $MOUNTS; do
  m="$(cd "$m" && pwd)"; args+=(-v "$m:$m")
  case "$PWD/" in "$m"/*) workdir="$PWD" ;; esac
done
case "$PWD/" in "$REPO_ROOT"/*|"$TRAIN_CACHE"/*) workdir="$PWD" ;; esac
args+=(-w "$workdir")
[ -t 0 ] && [ -t 1 ] && args+=(-it)
log="$LOG_DIR/$LOG_NAME-$(date +%Y%m%dT%H%M%S).log"
echo "image   $ref"
echo "model   $MODEL_DIR ($WEIGHTS)"
echo "run     $script $* (in $workdir)"
echo "log     $log"
set +e
docker run "${args[@]}" "$ref" -c "$setup" bash "$@" 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}
set -e
ln -sfn "$(basename "$log")" "$LOG_DIR/$LOG_NAME.log"
if [ "$rc" -ne 0 ]; then
  msg="$script stopped with exit code $rc"
  if [ "$rc" -eq 137 ]; then
    msg="$msg: killed (SIGKILL), most likely out of memory$(grep -qs -- --dequantize <<<"$*" && echo ': --dequantize needs ~90 GiB')"
    msg="$msg; the kernel log says: $(dmesg 2>/dev/null | grep -i -m1 -E 'out of memory|oom-kill|killed process' | tail -c 200 || echo '(no access: sudo dmesg | grep -i oom)')"
  fi
  echo "$msg" | tee -a "$log" >&2
  exit "$rc"
fi
