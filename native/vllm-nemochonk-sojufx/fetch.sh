#!/usr/bin/env bash
# What sojufx's recipe runs, at the commit and revision config.sh pins:
#
#   ./fetch.sh            all three, in this order
#   ./fetch.sh recipe     his repository at RECIPE_COMMIT in RECIPE_DIR
#   ./fetch.sh weights    his NVFP4 checkpoint (66.3 GB) at MODEL_REVISION in MODEL_DIR
#   ./fetch.sh image      his build.sh: the serving image IMAGE (~50 GB, 20-30 min)
# Each refuses with too little free disk (MIN_DISK_WEIGHTS / MIN_DISK_IMAGE GB) and
# beside a GPU job. HF_TOKEN in the environment if the Hub asks for one.
set -euo pipefail

. "$(dirname "${BASH_SOURCE[0]}")/config.sh"

want=("$@")
[ ${#want[@]} -gt 0 ] || want=(recipe weights image)
for w in "${want[@]}"; do
  case "$w" in recipe|weights|image) ;; *) echo "what to fetch: recipe, weights or image, not '$w'" >&2; exit 2 ;; esac
done
free_gb() {   # free GB on the filesystem of $1 (its nearest existing parent)
  local d=$1; while [ ! -d "$d" ]; do d=$(dirname "$d"); done
  df -Pk "$d" | awk 'NR == 2 { printf "%d", $4 / 1048576 }'
}
need_disk() {  # need_disk DIR GB WHAT
  local f; f=$(free_gb "$1")
  [ "$f" -ge "$2" ] || { echo "$3 needs ~$2 GB free; $f GB free at $1" >&2; exit 1; }
}
# large downloads and builds: never beside a GPU job (a Spark has hung so)
"$NS_ROOT/../scripts/mem-prep.sh" idle || exit 1

for w in "${want[@]}"; do
  case "$w" in
    recipe)
      echo "== $RECIPE_URL @ ${RECIPE_COMMIT:0:12} -> $RECIPE_DIR =="
      command -v git >/dev/null || { echo "git not found" >&2; exit 1; }
      mkdir -p "$WORK_DIR"
      [ -d "$RECIPE_DIR/.git" ] || git clone -q "$RECIPE_URL" "$RECIPE_DIR"
      if [ "$(git -C "$RECIPE_DIR" rev-parse HEAD)" != "$RECIPE_COMMIT" ]; then
        git -C "$RECIPE_DIR" fetch -q origin "$RECIPE_COMMIT" 2>/dev/null || git -C "$RECIPE_DIR" fetch -q origin
        git -C "$RECIPE_DIR" checkout -q --detach "$RECIPE_COMMIT"
      fi
      recipe_ok || { echo "$RECIPE_DIR is not his recipe at $RECIPE_COMMIT with its files unchanged:" >&2
                     git -C "$RECIPE_DIR" status --short >&2; exit 1; }
      echo "recipe at ${RECIPE_COMMIT:0:12}" ;;
    weights)
      echo "== $MODEL_REPO @ ${MODEL_REVISION:0:12} -> $MODEL_DIR =="
      command -v hf >/dev/null || {
        echo "hf not found: python3 -m venv ~/hf && ~/hf/bin/pip install -U huggingface_hub, then PATH=~/hf/bin:\$PATH" >&2
        exit 1; }
      [ -f "$MODEL_DIR/params.json" ] || need_disk "$MODEL_DIR" "$MIN_DISK_WEIGHTS" "the checkpoint"
      mkdir -p "$MODEL_DIR"
      HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}" hf download "$MODEL_REPO" --revision "$MODEL_REVISION" --local-dir "$MODEL_DIR" ;;
    image)
      echo "== his build.sh -> $IMAGE =="
      recipe_ok || { echo "no recipe at $RECIPE_COMMIT in $RECIPE_DIR: ./fetch.sh recipe" >&2; exit 1; }
      command -v docker >/dev/null && docker info >/dev/null 2>&1 || { echo "docker is not usable by $(id -un)" >&2; exit 1; }
      if docker image inspect "$IMAGE" >/dev/null 2>&1; then echo "$IMAGE is there already (docker rmi $IMAGE to build again)"; continue; fi
      need_disk "$(docker info -f '{{.DockerRootDir}}' 2>/dev/null || echo /var/lib/docker)" "$MIN_DISK_IMAGE" "the image build"
      (cd "$RECIPE_DIR" && TAG="$IMAGE" bash ./build.sh)
      recipe_ok || echo "note: his build.sh left changes in $RECIPE_DIR (git status there)" >&2 ;;
  esac
done
