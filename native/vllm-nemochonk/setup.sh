#!/usr/bin/env bash
# Once (and after a RECIPE_COMMIT change): the recipe at its pinned commit, the
# container image pinned in image.lock, then the recipe's own install.sh (Mistral's
# vLLM fork at its pinned commit + the recipe's sm_121 patch, a venv in the
# container on the image's torch / FlashInfer, the fork editable on the
# precompiled aarch64 CUDA 13.2 kernels; nothing is compiled).
#
#   ./setup.sh                      clone, pull, install
#   NEMO_HOME=~/nemochonk ./setup.sh
#                                   reuse an install made by hand with the recipe
#   VERIFY=1 ./setup.sh             also sha256sum -c the 63 GB of weights against the
#                                   recipe's scripts/weights.sha256 (minutes of reading)
#   rm image.lock && ./setup.sh     pin the image tag again (a new nightly on purpose)
set -euo pipefail

. "$(dirname "${BASH_SOURCE[0]}")/config.sh"

need_docker
command -v git >/dev/null || { echo "git not found" >&2; exit 1; }
[ -f "$MODEL_DIR/params.json" ] && [ -f "$MODEL_DIR/tekken.json" ] || {
  echo "no checkpoint at $MODEL_DIR (params.json / tekken.json missing); download it first:" >&2
  echo "  $NEMO_ROOT/../scripts/mem-prep.sh idle && hf download mistralai/NemoChonk-Nano-95B-A7B-Preview \\" >&2
  echo "    --revision $MODEL_REVISION --local-dir $MODEL_DIR" >&2
  exit 1; }
# a ~10 GB image pull and a pip install: never beside a GPU job (a Spark has hung so)
"$NEMO_ROOT/../scripts/mem-prep.sh" idle || exit 1

# 1. the recipe, at the pinned commit
mkdir -p "$STATE_DIR"
if [ ! -d "$RECIPE_DIR/.git" ]; then
  git clone -q "$RECIPE_URL" "$RECIPE_DIR"
fi
if [ "$(git -C "$RECIPE_DIR" rev-parse HEAD)" != "$RECIPE_COMMIT" ]; then
  git -C "$RECIPE_DIR" fetch -q origin "$RECIPE_COMMIT" 2>/dev/null || git -C "$RECIPE_DIR" fetch -q origin
  git -C "$RECIPE_DIR" checkout -q "$RECIPE_COMMIT"
fi
recipe_ok || {
  echo "$RECIPE_DIR is not the recipe at $RECIPE_COMMIT with its tree unchanged:" >&2
  git -C "$RECIPE_DIR" status --short >&2
  exit 1; }
echo "recipe  $RECIPE_DIR at ${RECIPE_COMMIT:0:12}"

# 2. the image, pinned by digest
ref="$(image_ref)"
echo "== docker pull $ref =="
docker pull "$ref"
if [ -z "$IMAGE_DIGEST" ]; then
  digest="$(docker image inspect --format '{{range .RepoDigests}}{{println .}}{{end}}' "$ref" |
    awk -F@ -v img="$IMAGE" '$1 == img { print $2; exit }')"
  [ -n "$digest" ] || { echo "no repository digest for $ref (docker image inspect $ref)" >&2; exit 1; }
  echo "$digest" > "$NEMO_ROOT/image.lock"
  IMAGE_DIGEST="$digest"
  echo "wrote $NEMO_ROOT/image.lock ($digest): commit it, so every start runs this build"
fi

# 3. the recipe's install (its own container name, mounts and versions from config.sh)
( recipe_env; "$RECIPE_DIR/scripts/install.sh" )

# 4. optionally, the weights against the recipe's list
if [ "${VERIFY:-0}" = 1 ]; then
  echo "== sha256sum -c (63 GB) =="
  (cd "$MODEL_DIR" && sha256sum -c "$RECIPE_DIR/scripts/weights.sha256")
fi
echo "ready: $NEMO_ROOT/serve.sh"
