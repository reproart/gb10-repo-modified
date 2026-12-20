#!/usr/bin/env bash
# Is the server up: the container, the vllm process in it, the API, the last log lines.
set -uo pipefail

. "$(dirname "${BASH_SOURCE[0]}")/config.sh"

need_docker
if ! docker inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
  echo "container $CONTAINER_NAME: none (./setup.sh, then ./serve.sh)"; exit 1
fi
echo "container $CONTAINER_NAME: $(docker inspect -f '{{.State.Status}}, image {{.Config.Image}}' "$CONTAINER_NAME")"
if docker exec "$CONTAINER_NAME" pgrep -f "vllm serve" >/dev/null 2>&1; then echo "vllm serve: running"; else echo "vllm serve: not running"; fi
if models=$(curl -sf -m 3 "http://127.0.0.1:$PORT/v1/models"); then
  echo "API :$PORT: $(printf '%s' "$models" | python3 -c 'import json, sys; print(", ".join(m["id"] for m in json.load(sys.stdin)["data"]))' 2>/dev/null || echo answers)"
else
  echo "API :$PORT: no answer"
fi
log="$NEMO_HOME/logs/serve_latest.log"
[ -f "$log" ] && { echo "--- $log"; tail -n 5 "$log"; }
