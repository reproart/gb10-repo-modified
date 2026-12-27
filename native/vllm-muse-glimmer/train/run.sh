#!/usr/bin/env bash
# Run a Python script of this lane in the Muse Glimmer vLLM image (pinned by
# ../image.lock): its PyTorch runs on sm_121 and has safetensors. For the
# training scripts, a venv in TRAIN_CACHE on top of the image's packages, once:
# transformers 5.27.1 (MuseGlimmerForConditionalGeneration) and peft 0.22.0.
#
#   ./run.sh train/muse_lora_probe.py probe ...      (probe.sh does this)
#   NOVENV=1 ./run.sh lora/dequant_base.py ...       (dequant.sh does this: the image's own packages)
#
# Mounted: the BF16 base (MODEL_BF16_DIR) and the NVFP4 checkpoint (read-only),
# this repository (read-only, at its own path), TRAIN_CACHE (read-write) and
# MOUNTS (space-separated directories, read-write). Paths are relative to this
# lane's directory. Needs the whole box: refuses next to a model server. One
# log per run in TRAIN_CACHE/logs (LOG_NAME.log points at the latest).
set -euo pipefail

LANE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$LANE/config.sh"
LOG_DIR="${LOG_DIR:-$TRAIN_CACHE/logs}"
MOUNTS="${MOUNTS:-}"
NOVENV="${NOVENV:-0}"
[ $# -ge 1 ] || { sed -n "2,15p" "$0" >&2; exit 2; }
script="$1"; shift
[ -f "$LANE/$script" ] || { echo "no $script in $LANE" >&2; exit 2; }
LOG_NAME="${LOG_NAME:-$(basename "${script%.py}")}"
PIP_PKGS="${PIP_PKGS:-transformers==5.27.1 peft==0.22.0}"

need_docker
ref="$(image_ref)"
docker image inspect "$ref" >/dev/null 2>&1 || { echo "container $ref not here: run $LANE/pull.sh" >&2; exit 1; }
for c in $(docker ps --format '{{.Names}}'); do
  case "$c" in gb10-*|qwen38-flash*|tfv41-*|glm53-*|nemochonk*)
    echo "container $c runs: this needs the whole box, stop it first" >&2; exit 1 ;;
  esac
done
"$LANE/../scripts/mem-prep.sh" "$([ "$MEM_PREP" = 1 ] && echo prep || echo status)" || true
mkdir -p "$TRAIN_CACHE" "$LOG_DIR"
REPO_ROOT="$(cd "$LANE/../.." && pwd)"

# shellcheck disable=SC2016  # expanded in the container
setup='set -e
if [ "$NOVENV" = 1 ]; then exec python3 "$LANE/$SCRIPT" "$@"; fi
V=$TRAIN_CACHE/venv-muse-$(echo "$PIP_PKGS" | md5sum | cut -c1-8)
if [ ! -x "$V/bin/python" ] && ! { [ -d "$V.target" ] && [ -f "$V.target/.done" ]; }; then
  echo "installing into $V: $PIP_PKGS"
  if python3 -m venv --system-site-packages "$V" 2>/dev/null; then
    "$V/bin/pip" install -q $PIP_PKGS || { rm -rf "$V"; exit 1; }
  else  # no venv module in the image: a --target directory without dependencies (the image torch stays)
    rm -rf "$V"
    pip install -q --no-deps --target "$V.target" $PIP_PKGS accelerate "huggingface-hub>=2.4,<3" \
      "tokenizers>=0.23.1,<0.24" "safetensors>=0.8" "regex>=2025.10.22" "kernels>=0.19.1,<0.20" typer psutil
    touch "$V.target/.done"
  fi
fi
if [ -x "$V/bin/python" ]; then exec "$V/bin/python" "$LANE/$SCRIPT" "$@"; fi
export PYTHONPATH=$V.target${PYTHONPATH:+:$PYTHONPATH}
exec python3 "$LANE/$SCRIPT" "$@"'

args=(
  --rm --init --name gb10-train-muse
  --gpus all --ipc host --network host --shm-size 16g
  --ulimit memlock=-1 --ulimit stack=67108864
  -e "TRAIN_CACHE=$TRAIN_CACHE" -e "PIP_PKGS=$PIP_PKGS" -e "NOVENV=$NOVENV"
  -e "LANE=$LANE" -e "SCRIPT=$script"
  -e "HF_HOME=$TRAIN_CACHE/hf" -e "TRITON_CACHE_DIR=$TRAIN_CACHE/triton" -e PYTHONUNBUFFERED=1
  --entrypoint bash
)
# Each path once: docker refuses a second mount at the same point ("Duplicate
# mount point"), so read-write (TRAIN_CACHE, MOUNTS) first and a read-only one
# only where nothing is mounted yet (dequant.sh hands MODEL_BF16_DIR over in
# MOUNTS to write it).
mounted=" "
add_mount() {  # add_mount <dir> [ro]
  local d
  d="$(cd "$1" && pwd)" || { echo "no directory $1 to mount" >&2; exit 2; }
  case "$mounted" in *" $d "*) return 0 ;; esac
  mounted="$mounted$d "
  args+=(-v "$d:$d${2:+:$2}")
}
workdir="$TRAIN_CACHE"
add_mount "$TRAIN_CACHE"
for m in $MOUNTS; do
  add_mount "$m"
  m="$(cd "$m" && pwd)"; case "$PWD/" in "$m"/*) workdir="$PWD" ;; esac
done
add_mount "$REPO_ROOT" ro
[ -d "$MODEL_DIR" ] && add_mount "$MODEL_DIR" ro
[ -d "$MODEL_BF16_DIR" ] && add_mount "$MODEL_BF16_DIR" ro
case "$PWD/" in "$REPO_ROOT"/*|"$TRAIN_CACHE"/*) workdir="$PWD" ;; esac
args+=(-w "$workdir")
[ -t 0 ] && [ -t 1 ] && args+=(-it)
log="$LOG_DIR/$LOG_NAME-$(date +%Y%m%dT%H%M%S).log"
echo "image   $ref"
echo "run     $script $* (in $workdir)"
echo "log     $log"
set +e
docker run "${args[@]}" "$ref" -c "$setup" bash "$@" 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}
# The container runs as root, so what it wrote (adapters, checkpoints, venvs) is root's, and
# safetensors leaves some files mode 600: a later docker of another image, or the user,
# could not read them. Hand TRAIN_CACHE and MOUNTS back to whoever started this, the same image.
if [ "$(id -u)" != 0 ]; then
  own=("$(cd "$TRAIN_CACHE" && pwd)")
  for m in $MOUNTS; do
    m="$(cd "$m" && pwd)"; case " ${own[*]} " in *" $m "*) ;; *) own+=("$m") ;; esac
  done
  own_vols=(); for d in "${own[@]}"; do own_vols+=(-v "$d:$d"); done
  docker run --rm --entrypoint chown "${own_vols[@]}" "$ref" -R "$(id -u):$(id -g)" "${own[@]}" >/dev/null 2>&1 ||
    echo "warning: could not hand ${own[*]} back to $(id -un) (sudo chown -R $(id -un): <dir>)" >&2
fi
set -e
ln -sfn "$(basename "$log")" "$LOG_DIR/$LOG_NAME.log"
if [ "$rc" -ne 0 ]; then
  msg="$script stopped with exit code $rc"
  if [ "$rc" -eq 137 ]; then
    kl="$(dmesg 2>/dev/null || true)"
    oom="$(grep -i -m1 -E 'out of memory|oom-kill|killed process' <<< "$kl" | tail -c 200 || true)"
    msg="$msg: killed (SIGKILL), most likely out of memory; the kernel log says: ${oom:-(no access: sudo dmesg | grep -i oom)}"
  fi
  echo "$msg" | tee -a "$log" >&2
  exit "$rc"
fi
