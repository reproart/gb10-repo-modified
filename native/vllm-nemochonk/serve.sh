#!/usr/bin/env bash
# Start mistralai/NemoChonk-Nano-95B-A7B-Preview (95B MoE, 6.7B active, GDP linear
# attention + sparse MQA, 1M context, MTP, images, tools) on one DGX Spark: the
# recipe's start.sh with config.sh's values. It returns once the API answers
# (up to 10 min; the weights load in ~1 min); the server keeps running in the
# container until ./stop.sh. Knobs in config.sh:
#
#   ./setup.sh                          once: recipe, image (image.lock), install
#   ./serve.sh                          VARIANT=E32, MTP 3, 1M context, :8888, model id nemochonk-nano
#   VARIANT=E ./serve.sh                INT4 group 16: closer to the checkpoint, ~5% slower
#   VARIANT=B ./serve.sh                8-bit MXFP8: closer still, ~25% slower
#   MTP=0 ./serve.sh                    plain decode
#   MAXSEQS=32 ./serve.sh               more requests at once (16 by default)
#   ./serve.sh --enable-prefix-caching  extra arguments go to `vllm serve` (plain words only:
#                                       the recipe passes them through bash -c unquoted)
#   FOLLOW=1 ./serve.sh                 then follow the server's log (Ctrl-C leaves it running)
#
# Then, as for the other servers here (same port; the bench falls back to a
# top-level reasoning_effort, as this server takes no chat_template_kwargs):
#   python3 ../bench/perf.py --only decode decode-ru decode-en
set -euo pipefail

. "$(dirname "${BASH_SOURCE[0]}")/config.sh"

need_docker
recipe_ok || { echo "the recipe is not at $RECIPE_DIR (pinned ${RECIPE_COMMIT:0:12}): run $NEMO_ROOT/setup.sh" >&2; exit 1; }
[ -x "$NEMO_HOME/venv/bin/vllm" ] || { echo "no install in $NEMO_HOME (venv/bin/vllm): run $NEMO_ROOT/setup.sh" >&2; exit 1; }
[ -f "$MODEL_DIR/params.json" ] || { echo "no checkpoint at $MODEL_DIR: see MODEL_DIR in $NEMO_ROOT/config.sh" >&2; exit 1; }
ref="$(image_ref)"
docker image inspect "$ref" >/dev/null 2>&1 || { echo "image $ref not here: run $NEMO_ROOT/setup.sh" >&2; exit 1; }
[ -n "$IMAGE_DIGEST" ] || echo "warning: no image.lock, running whatever $IMAGE:$IMAGE_TAG is locally (./setup.sh pins it)" >&2
case "$VARIANT" in
  E32|E|B|A|S2|stock|C|C_MX8HEAD|D|D16) ;;
  *) echo "VARIANT must be E32, E, B, A, S2, stock, C, C_MX8HEAD, D or D16, not '$VARIANT'" >&2; exit 2 ;;
esac
if curl -sf -m 2 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
  echo "something already answers on :$PORT (./status.sh; ./stop.sh, or PORT=...)" >&2
  exit 1
fi

# The container keeps the mounts and image it was created with: made again when
# they differ from config.sh's and no server runs in it.
if docker inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
  if docker exec "$CONTAINER_NAME" pgrep -f "vllm serve" >/dev/null 2>&1; then
    echo "a server already runs in $CONTAINER_NAME: ./stop.sh first" >&2
    exit 1
  fi
  want="$(readlink -f "$MODEL_DIR"):/model $(readlink -f "$NEMO_HOME"):/work $(readlink -f "$RECIPE_DIR"):/recipe"
  have=" $(docker inspect -f '{{range .Mounts}}{{.Source}}:{{.Destination}} {{end}}' "$CONTAINER_NAME")"
  stale=""
  for m in $want; do [[ "$have" == *" $m "* ]] || stale="mount $m"; done
  [ "$(docker inspect -f '{{.Config.Image}}' "$CONTAINER_NAME")" = "$ref" ] || stale="image (now $ref)"
  if [ -n "$stale" ]; then
    echo "container $CONTAINER_NAME predates this $stale: making it again"
    docker rm -f "$CONTAINER_NAME" >/dev/null
  fi
fi

mem_line=$("$NEMO_ROOT/../scripts/mem-prep.sh" "$([ "$MEM_PREP" = 1 ] && echo prep || echo status)" 2>&1 || true)
[ -n "$mem_line" ] && echo "${mem_line#\[*\] }"
echo "NemoChonk Nano: variant $VARIANT, MTP $MTP ($MTP_TOKENS), context $MAXLEN, $MAXSEQS requests, GMU $GMU, :$PORT"
( recipe_env; "$RECIPE_DIR/scripts/start.sh" "$@" )
echo "API http://<host>:$PORT/v1, model nemochonk-nano; log $NEMO_HOME/logs/serve_latest.log; ./stop.sh"
if [ "${FOLLOW:-0}" = 1 ]; then
  exec tail -n 50 -F "$NEMO_HOME/logs/serve_latest.log"
fi
