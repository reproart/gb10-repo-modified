#!/usr/bin/env bash
# Download what Diffbot's recipe runs, at the revisions config.sh pins:
#
#   ./fetch.sh            both
#   ./fetch.sh repo       their repository (~1.6 GB: the t5a drafter, its mix, recipe/),
#                         checked against its SHA256SUMS
#   ./fetch.sh base       the base weights at 1fb4134b in BASE_DIR: hard links to
#                         ../sglang-inkling's OUR_BASE_DIR (the same bytes) plus 1fb4134b's
#                         config.json, or a download (~20 GB) when OUR_BASE_DIR is missing
#                         or on another filesystem; checked against their base list
# HF_TOKEN in the environment if the Hub asks for one.
set -euo pipefail

. "$(dirname "${BASH_SOURCE[0]}")/config.sh"

command -v hf >/dev/null || {
  echo "hf not found: python3 -m venv ~/hf && ~/hf/bin/pip install -U huggingface_hub, then PATH=~/hf/bin:\$PATH" >&2
  exit 1; }
want=("$@")
[ ${#want[@]} -gt 0 ] || want=(repo base)
for w in "${want[@]}"; do
  case "$w" in repo|base) ;; *) echo "what to fetch: repo or base, not '$w'" >&2; exit 2 ;; esac
done
# large downloads: never beside a GPU job (a Spark has hung so)
"$IDB_ROOT/../scripts/mem-prep.sh" idle || exit 1
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
rmtree() { python3 -c 'import shutil, sys; shutil.rmtree(sys.argv[1], ignore_errors=True)' "$1"; }

for w in "${want[@]}"; do
  if [ "$w" = repo ]; then
    echo "== $DIFFBOT_REPO @ ${DIFFBOT_REVISION:0:12} -> $DIFFBOT_DIR =="
    mkdir -p "$DIFFBOT_DIR"
    hf download "$DIFFBOT_REPO" --revision "$DIFFBOT_REVISION" --local-dir "$DIFFBOT_DIR"
    (cd "$DIFFBOT_DIR" && sha256sum --quiet -c SHA256SUMS) || { echo "$DIFFBOT_DIR differs from its SHA256SUMS" >&2; exit 1; }
    echo "every file matches SHA256SUMS"
    continue
  fi
  sums="$DIFFBOT_DIR/recipe/base-${BASE_REVISION:0:8}.sha256"
  [ -f "$sums" ] || { echo "no $sums: ./fetch.sh repo first" >&2; exit 1; }
  echo "== $BASE_REPO @ ${BASE_REVISION:0:12} -> $BASE_DIR =="
  mkdir -p "$BASE_DIR"
  linked=0
  if [ -f "$OUR_BASE_DIR/model-00001-of-00001.safetensors" ] &&
     ln -f "$OUR_BASE_DIR/model-00001-of-00001.safetensors" "$BASE_DIR/model-00001-of-00001.safetensors" 2>/dev/null; then
    # every file of their list but config.json, linked: never written in place (the
    # container mounts BASE_DIR read-only), so both folders keep the same bytes
    while read -r _ f; do
      [ "$f" = config.json ] && continue
      [ -f "$OUR_BASE_DIR/$f" ] || { echo "$OUR_BASE_DIR has no $f" >&2; exit 1; }
      mkdir -p "$BASE_DIR/$(dirname "$f")"
      ln -f "$OUR_BASE_DIR/$f" "$BASE_DIR/$f"
    done < "$sums"
    tmp=$(mktemp -d "$BASE_DIR/.config.XXXXXX")
    hf download "$BASE_REPO" config.json --revision "$BASE_REVISION" --local-dir "$tmp" >/dev/null
    rm -f "$BASE_DIR/config.json"   # a link from an earlier run would be written through otherwise
    mv "$tmp/config.json" "$BASE_DIR/config.json"
    rmtree "$tmp"
    linked=1
  else
    [ -d "$OUR_BASE_DIR" ] && echo "no hard links from $OUR_BASE_DIR (another filesystem?): downloading"
    hf download "$BASE_REPO" --revision "$BASE_REVISION" --local-dir "$BASE_DIR"
  fi
  echo "checking $BASE_DIR against $(basename "$sums") (about a minute)"
  (cd "$BASE_DIR" && sha256sum --quiet -c "$sums") || { echo "$BASE_DIR differs from $sums" >&2; exit 1; }
  [ "$linked" = 1 ] && echo "hard links to $OUR_BASE_DIR, config.json of ${BASE_REVISION:0:8}: no extra disk"
  echo "base weights ok"
done
