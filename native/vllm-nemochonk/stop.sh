#!/usr/bin/env bash
# Stop the server (the recipe's stop.sh: the vllm process in the container). The
# container keeps idling on `sleep infinity` and holds no GPU memory;
# STOP_CONTAINER=1 stops it too (serve.sh starts it again).
set -euo pipefail

. "$(dirname "${BASH_SOURCE[0]}")/config.sh"

need_docker
docker inspect "$CONTAINER_NAME" >/dev/null 2>&1 || { echo "no container $CONTAINER_NAME"; exit 0; }
if recipe_ok; then
  ( recipe_env; "$RECIPE_DIR/scripts/stop.sh" )
else  # the recipe's checkout is gone or moved: the same, by hand
  docker exec "$CONTAINER_NAME" pkill -f "vllm serve" 2>/dev/null || echo "not running"
fi
if [ "${STOP_CONTAINER:-0}" = 1 ]; then
  docker stop "$CONTAINER_NAME" >/dev/null && echo "container $CONTAINER_NAME stopped"
fi
