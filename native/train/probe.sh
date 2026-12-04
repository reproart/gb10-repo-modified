#!/usr/bin/env bash
# The LoRA training probe for Qwen4-35B-A3B (qwen4_lora_probe.py), in the
# serving image (lmsysorg/sglang:qwen4, pinned by ../sglang-qwen4/image.lock):
# its PyTorch already runs on sm_121. On top, once, into TRAIN_CACHE:
# transformers 5.26.0 (qwen4_moe; FP8 layers / experts with an input backward),
# peft, kernels (the finegrained-fp8 Triton kernel, fetched from the Hugging Face
# Hub at the first FP8 matmul) and flash-linear-attention (GDN with a backward).
#
#   ./probe.sh                                   FP8 checkpoint, 512 / 2048 / 4096 tokens
#   ./probe.sh --dequantize                      experts as BF16 (no FP8 kernel; ~64 GiB more)
#   ./probe.sh --lengths 1024 --steps 8          any qwen4_lora_probe.py flag
# then, with the server up (../sglang-qwen4/serve.sh, any STRATEGY):
#   python3 qwen4_lora_probe.py compare
#
# Needs the whole box: refuses next to a model server. Output (probe-<time>.log,
# probe.log -> the latest, base-logprobs*.json, adapter/) goes to
# TRAIN_CACHE/probe-out.
set -euo pipefail

TRAIN_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$TRAIN_ROOT/../sglang-qwen4/config.sh"
TRAIN_CACHE="${TRAIN_CACHE:-$HOME/.cache/gb10-train}"
PROBE_OUT="${PROBE_OUT:-$TRAIN_CACHE/probe-out}"
PIP_PKGS="${PIP_PKGS:-transformers==5.26.0 peft==0.22.0 kernels==0.19.1 flash-linear-attention==0.6.1 fla-core==0.6.1}"

need_docker
ref="$(image_ref)"
docker image inspect "$ref" >/dev/null 2>&1 || { echo "container $ref not here: run ../sglang-qwen4/pull.sh" >&2; exit 1; }
[ -f "$MODEL_DIR/config.json" ] || { echo "no checkpoint at $MODEL_DIR" >&2; exit 1; }
for c in $(docker ps --format '{{.Names}}'); do
  case "$c" in gb10-*|qwen38-flash*|tfv41-*|glm53-*)
    echo "container $c runs: the probe needs the whole box, stop it first" >&2; exit 1 ;;
  esac
done
if pgrep -f "sglang.launch_server" >/dev/null 2>&1; then
  echo "an SGLang server is running: stop it first" >&2; exit 1
fi
"$TRAIN_ROOT/../scripts/mem-prep.sh" "$([ "$MEM_PREP" = 1 ] && echo prep || echo status)" || true
mkdir -p "$TRAIN_CACHE" "$PROBE_OUT"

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
exec $PY /gb10-train/qwen4_lora_probe.py probe --model "$MODEL_DIR" --out "$PROBE_OUT" "$@"'

args=(
  --rm --init --name gb10-train-probe
  --gpus all --ipc host --network host --shm-size 16g
  --ulimit memlock=-1 --ulimit stack=67108864
  -v "$MODEL_DIR:$MODEL_DIR:ro"
  -v "$TRAIN_ROOT:/gb10-train:ro"
  -v "$TRAIN_CACHE:$TRAIN_CACHE"
  -e "TRAIN_CACHE=$TRAIN_CACHE" -e "PROBE_OUT=$PROBE_OUT" -e "MODEL_DIR=$MODEL_DIR" -e "PIP_PKGS=$PIP_PKGS"
  -e "HF_HOME=$TRAIN_CACHE/hf" -e "TRITON_CACHE_DIR=$TRAIN_CACHE/triton" -e PYTHONUNBUFFERED=1
  --entrypoint bash
)
[ -t 0 ] && [ -t 1 ] && args+=(-it)
# One log per run (probe-<time>.log), probe.log points at the latest.
log="$PROBE_OUT/probe-$(date +%Y%m%dT%H%M%S).log"
echo "image   $ref"
echo "model   $MODEL_DIR ($WEIGHTS)"
echo "out     $PROBE_OUT (log: $log)"
set +e
docker run "${args[@]}" "$ref" -c "$setup" bash "$@" 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}
set -e
ln -sfn "$(basename "$log")" "$PROBE_OUT/probe.log"
if [ "$rc" -ne 0 ]; then
  msg="the probe stopped with exit code $rc"
  if [ "$rc" -eq 137 ]; then
    msg="$msg: killed (SIGKILL), most likely out of memory$(grep -qs -- --dequantize <<<"$*" && echo ': --dequantize needs ~90 GiB')"
    msg="$msg; the kernel log says: $(dmesg 2>/dev/null | grep -i -m1 -E 'out of memory|oom-kill|killed process' | tail -c 200 || echo '(no access: sudo dmesg | grep -i oom)')"
  fi
  echo "$msg" | tee -a "$log" >&2
  exit "$rc"
fi
