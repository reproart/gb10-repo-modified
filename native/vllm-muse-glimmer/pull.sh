#!/usr/bin/env bash
# Fetch the Muse Glimmer vLLM image and pin it.
#
#   ./pull.sh        image.lock present: pull exactly that digest
#                    no image.lock: pull the tag, write image.lock (commit it: serve.sh
#                    then always runs this build, whatever the tag becomes)
#   rm image.lock && ./pull.sh
#                    move to the tag's newer build on purpose
set -euo pipefail

. "$(dirname "${BASH_SOURCE[0]}")/config.sh"

need_docker
# ~36 GB: never beside a GPU job (../scripts/mem-prep.sh idle; a Spark has hung so).
"$MG_ROOT/../scripts/mem-prep.sh" idle || exit 1
ref="$(image_ref)"
echo "== docker pull $ref (~36 GB) =="
docker pull "$ref"

digest="$(docker image inspect --format '{{range .RepoDigests}}{{println .}}{{end}}' "$ref" |
  awk -F@ -v img="$IMAGE" '$1 == img { print $2; exit }')"
if [ -z "$digest" ]; then
  echo "no repository digest for $ref (docker image inspect $ref)" >&2
  exit 1
fi
echo "digest $digest"
if [ -z "$IMAGE_DIGEST" ]; then
  echo "$digest" > "$MG_ROOT/image.lock"
  echo "wrote $MG_ROOT/image.lock: commit it, so every serve runs this build"
fi
