#!/usr/bin/env bash
# serve.sh / stop.sh against stubs (no GPU, no docker, no network): a stand-in
# recipe at a commit of its own records what it is started with, `docker` and
# `curl` are scripts that answer per case. Checks: the recipe gets config.sh's
# values (port 8888, the variant, the container name, the image by digest) and
# serve.sh's extra arguments; it refuses without an install, with a busy port,
# with a server already in the container and with an unknown variant; a container
# made with other mounts or another image is made again, one that fits is kept.
#   ./test-lane.sh
# shellcheck disable=SC2016,SC2319  # the stubs' $ expand when they run; check takes the last test's status
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT
fails=0
check() { if [ "$2" = 0 ]; then echo "ok   $1"; else echo "FAIL $1"; fails=$((fails + 1)); fi; }

# the stand-in recipe: start.sh / stop.sh write their environment and arguments
R="$T/recipe"; mkdir -p "$R/scripts"
cat > "$R/scripts/start.sh" <<'EOF'
#!/usr/bin/env bash
{ echo "PORT=$PORT VARIANT=$VARIANT MTP=$MTP MTP_TOKENS=$MTP_TOKENS MAXSEQS=$MAXSEQS CONTAINER=$CONTAINER IMAGE=$IMAGE"
  echo "NEMO_HOME=$NEMO_HOME MODEL_DIR=$MODEL_DIR ARGS=$*"; } > "$STUB/started"
EOF
printf '#!/usr/bin/env bash\necho stopped > "$STUB/stopped"\n' > "$R/scripts/stop.sh"
chmod +x "$R/scripts/"*.sh
git -C "$R" init -q && git -C "$R" add -A && git -C "$R" -c user.email=t@t -c user.name=t commit -qm r
RC="$(git -C "$R" rev-parse HEAD)"

N="$T/nemo"; mkdir -p "$N/venv/bin" "$N/logs"; printf '#!/bin/sh\n' > "$N/venv/bin/vllm"; chmod +x "$N/venv/bin/vllm"
M="$T/model"; mkdir -p "$M"; touch "$M/params.json" "$M/tekken.json"
B="$T/bin"; mkdir -p "$B"
# docker: STUB_CONTAINER (none|idle|busy), STUB_MOUNTS, STUB_IMAGE; every call logged
cat > "$B/docker" <<'EOF'
#!/usr/bin/env bash
echo "docker $*" >> "$STUB/docker.log"
case "$1" in
  info) exit 0 ;;
  image) exit 0 ;;
  inspect)
    [ "$STUB_CONTAINER" = none ] && exit 1
    case "$*" in
      *Mounts*) echo "$STUB_MOUNTS" ;;
      *Config.Image*) echo "$STUB_IMAGE" ;;
    esac
    exit 0 ;;
  exec) [ "$STUB_CONTAINER" = busy ] && exit 0; exit 1 ;;
  rm) exit 0 ;;
esac
exit 0
EOF
printf '#!/usr/bin/env bash\n[ "${STUB_PORT_BUSY:-0}" = 1 ] && { echo "{\\"data\\":[]}"; exit 0; }\nexit 7\n' > "$B/curl"
chmod +x "$B/docker" "$B/curl"

run() {  # run <script> [args...]: the lane's script in a fresh stub state; output in $T/out
  local script="$1"
  shift
  rm -f "$T/started" "$T/stopped" "$T/docker.log"
  env PATH="$B:$PATH" STUB="$T" RECIPE_DIR="$R" RECIPE_COMMIT="$RC" NEMO_HOME="$N" MODEL_DIR="$M" \
    IMAGE_DIGEST=sha256:abc MEM_PREP=0 STUB_CONTAINER="${STUB_CONTAINER:-none}" \
    STUB_MOUNTS="${STUB_MOUNTS:-}" STUB_IMAGE="${STUB_IMAGE:-}" STUB_PORT_BUSY="${STUB_PORT_BUSY:-0}" \
    "$HERE/$script" "$@" > "$T/out" 2>&1
}
fits="$(readlink -f "$M"):/model $(readlink -f "$N"):/work $(readlink -f "$R"):/recipe "

run serve.sh --enable-prefix-caching; rc=$?
[ "$rc" = 0 ] && grep -q "PORT=8888 VARIANT=E32 MTP=1 MTP_TOKENS=3 MAXSEQS=16 CONTAINER=gb10-vllm-nemochonk IMAGE=vllm/vllm-omni@sha256:abc" "$T/started" 2>/dev/null
check "the recipe gets config.sh's values and the image by digest" $?
grep -q "ARGS=--enable-prefix-caching" "$T/started" 2>/dev/null; check "extra arguments reach start.sh" $?
grep -q "NEMO_HOME=$N MODEL_DIR=$M" "$T/started" 2>/dev/null; check "NEMO_HOME and MODEL_DIR passed" $?

VARIANT=B MAXSEQS=32 run serve.sh
grep -q "VARIANT=B MTP=1 MTP_TOKENS=3 MAXSEQS=32" "$T/started" 2>/dev/null; check "VARIANT and MAXSEQS from the shell" $?

VARIANT=X run serve.sh; rc=$?
[ "$rc" = 2 ] && [ ! -f "$T/started" ]; check "an unknown variant: exit 2, not started" $?

STUB_PORT_BUSY=1 run serve.sh; rc=$?
[ "$rc" = 1 ] && [ ! -f "$T/started" ] && grep -q "already answers on :8888" "$T/out"; check "a busy port refused" $?

STUB_CONTAINER=busy run serve.sh; rc=$?
[ "$rc" = 1 ] && [ ! -f "$T/started" ] && grep -q "already runs in gb10-vllm-nemochonk" "$T/out"; check "a server in the container refused" $?

STUB_CONTAINER=idle STUB_MOUNTS="$fits" STUB_IMAGE=vllm/vllm-omni@sha256:abc run serve.sh
! grep -q "docker rm" "$T/docker.log" && [ -f "$T/started" ]; check "a container that fits is kept" $?

STUB_CONTAINER=idle STUB_MOUNTS="/elsewhere:/model $(readlink -f "$N"):/work $(readlink -f "$R"):/recipe " \
  STUB_IMAGE=vllm/vllm-omni@sha256:abc run serve.sh
grep -q "docker rm -f gb10-vllm-nemochonk" "$T/docker.log" && [ -f "$T/started" ]; check "other mounts: made again" $?

STUB_CONTAINER=idle STUB_MOUNTS="$fits" STUB_IMAGE=vllm/vllm-omni:nightly run serve.sh
grep -q "docker rm -f gb10-vllm-nemochonk" "$T/docker.log"; check "another image: made again" $?

mv "$N/venv/bin/vllm" "$T/vllm.off"; run serve.sh; rc=$?; mv "$T/vllm.off" "$N/venv/bin/vllm"
[ "$rc" = 1 ] && grep -q "run .*setup.sh" "$T/out"; check "no install: points to setup.sh" $?

RC_SAVE="$RC"; RC=0000000000000000000000000000000000000000; run serve.sh; rc=$?; RC="$RC_SAVE"
[ "$rc" = 1 ] && grep -q "the recipe is not at" "$T/out"; check "the recipe at another commit refused" $?

STUB_CONTAINER=idle run stop.sh
[ -f "$T/stopped" ]; check "stop.sh runs the recipe's stop.sh" $?

if [ "$fails" = 0 ]; then echo "test-lane: all ok"; else echo "test-lane: $fails failed"; exit 1; fi
