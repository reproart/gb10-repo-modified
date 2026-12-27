#!/usr/bin/env bash
# dequant.sh, probe.sh, sft.sh and run.sh against stubs (no GPU, no docker): `docker`
# records the command it would run. Checks the mounts (each path once: docker
# refuses a duplicate mount point; the BF16 directory writable for dequant.sh,
# read-only for probe.sh; MOUNTS overlapping the defaults, paths with a trailing
# slash), the script and its arguments (sft.sh: ../../train/sft.py on the BF16 base),
# NOVENV, and the refusals (a model server running, an existing BF16 copy, no BF16
# base, no checkpoint).
#   ./train/test-train.sh
# shellcheck disable=SC2319  # check takes the status of the test before it
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LANE="$(cd "$HERE/.." && pwd)"
REPO_ROOT="$(cd "$LANE/../.." && pwd)"
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT
fails=0
check() { if [ "$2" = 0 ]; then echo "ok   $1"; else echo "FAIL $1"; fails=$((fails + 1)); fi; }

M="$T/model"; C="$T/cache"; mkdir -p "$M" "$C"; echo '{}' > "$M/config.json"
B="$T/bin"; mkdir -p "$B"
cat > "$B/docker" <<'STUB'
#!/usr/bin/env bash
case "$1" in
  info|image) exit 0 ;;
  ps) [ -n "${STUB_PS:-}" ] && echo "$STUB_PS"; exit 0 ;;
  run) shift
       if [ "$1 $2 $3" = "--rm --entrypoint chown" ]; then printf '%s\n' "$@" > "$STUB/chown"
       else printf '%s\n' "$@" > "$STUB/cmd"; fi
       exit 0 ;;
esac
exit 0
STUB
cat > "$B/id" <<'STUB'
#!/bin/sh
case "$1" in -u) echo 1000 ;; -g) echo 1000 ;; -un) echo spark ;; *) echo "uid=1000(spark)" ;; esac
STUB
chmod +x "$B/docker" "$B/id"

run() {  # run <script> [VAR=value ...] -- [args]: with the stand-ins; the command in $T/cmd
  local s="$1"; shift
  local envs=()
  while [ $# -gt 0 ] && [ "$1" != -- ]; do envs+=("$1"); shift; done
  [ "${1:-}" = -- ] && shift
  rm -f "$T/cmd" "$T/chown"
  env PATH="$B:$PATH" STUB="$T" IMAGE_DIGEST=sha256:abc MEM_PREP=0 IDLE_CHECK=0 MIN_FREE_GB=0 \
    MODEL_DIR="$M" MODEL_BF16_DIR="$T/bf16" TRAIN_CACHE="$C" "${envs[@]}" "$HERE/$s" "$@" > "$T/out" 2>&1
}
has() { grep -qxF -- "$1" "$T/cmd" 2>/dev/null; }
after() { grep -A1 -xF -- "$1" "$T/cmd" 2>/dev/null | sed -n 2p; }  # the argument after $1
vols() { grep -A1 -xF -- -v "$T/cmd" | grep -v -xF -- -v | grep -v -x -- --; }   # every -v value
nodup() { [ -z "$(vols | cut -d: -f2 | sort | uniq -d)" ]; }                    # no mount point twice
env_is() { has "$1"; }

rm -rf "$T/bf16"; run dequant.sh; rc=$?
[ "$rc" = 0 ] && has "$T/bf16:$T/bf16" && ! has "$T/bf16:$T/bf16:ro" && nodup
check "dequant.sh: the BF16 directory mounted once, writable (was: twice, docker refused)" $?
has "$M:$M:ro" && has "$REPO_ROOT:$REPO_ROOT:ro" && has "$C:$C" && env_is NOVENV=1 && env_is SCRIPT=lora/dequant_base.py
check "dequant.sh: checkpoint and repo read-only, TRAIN_CACHE writable, NOVENV=1, dequant_base.py" $?
[ "$(after --src)" = "$M" ] && [ "$(after --out)" = "$T/bf16" ]
check "dequant.sh: --src the checkpoint, --out the BF16 directory" $?

echo '{}' > "$T/bf16/config.json"
run dequant.sh; rc=$?
[ "$rc" != 0 ] && [ ! -f "$T/cmd" ] && grep -q "is there already" "$T/out"
check "dequant.sh: refuses a BF16 directory that is not empty" $?

run probe.sh; rc=$?
[ "$rc" = 0 ] && has "$T/bf16:$T/bf16:ro" && has "$M:$M:ro" && env_is NOVENV=0 && env_is SCRIPT=train/muse_lora_probe.py && nodup
check "probe.sh: BF16 base and checkpoint read-only, the venv, muse_lora_probe.py" $?
[ "$(after --model)" = "$T/bf16" ] && [ "$(after --out)" = "$C/muse-probe-out" ]
check "probe.sh: --model the BF16 base, --out TRAIN_CACHE/muse-probe-out" $?

run probe.sh MOUNTS="$M $C $T/bf16"; rc=$?
[ "$rc" = 0 ] && nodup && has "$M:$M" && has "$C:$C" && has "$T/bf16:$T/bf16" && ! has "$M:$M:ro"
check "run.sh: MOUNTS naming the checkpoint, TRAIN_CACHE and the BF16 base: each once, writable" $?
[ "$(grep -cxF -- "$C:$C" "$T/chown")" = 1 ] && grep -qxF -- "$T/bf16:$T/bf16" "$T/chown"
check "run.sh: handing back covers MOUNTS too, each directory once" $?

run probe.sh MODEL_BF16_DIR="$T/bf16/" MOUNTS="$T/bf16/"; rc=$?
[ "$rc" = 0 ] && nodup && has "$T/bf16:$T/bf16"
check "run.sh: a trailing slash is the same path" $?

run sft.sh -- --data hooks.jsonl --name hooks; rc=$?
[ "$rc" = 0 ] && env_is SCRIPT=../train/sft.py && [ -f "$LANE/../train/sft.py" ] && [ "$(after --model)" = "$T/bf16" ] &&
  [ "$(after --data)" = hooks.jsonl ] && [ "$(tail -n 1 "$T/cmd")" = hooks ] && has "$T/bf16:$T/bf16:ro" && env_is NOVENV=0 && nodup
check "sft.sh: ../../train/sft.py on the BF16 base (read-only), the venv, the arguments passed on" $?
grep -qxF -- "-R" "$T/chown" && grep -qxF -- "1000:1000" "$T/chown" && grep -qxF -- "$C" "$T/chown" &&
  grep -qxF -- "$C:$C" "$T/chown"
check "run.sh: afterwards TRAIN_CACHE goes back to the user (root's files from the container, mode 600)" $?

run probe.sh STUB_PS=gb10-vllm-muse-glimmer; rc=$?
[ "$rc" != 0 ] && [ ! -f "$T/cmd" ] && grep -q "needs the whole box" "$T/out"
check "run.sh: refuses next to a model server" $?

run probe.sh MOUNTS="$T/nope"; rc=$?
[ "$rc" != 0 ] && [ ! -f "$T/cmd" ]
check "run.sh: refuses a MOUNTS directory that is not there" $?

rm -rf "$T/bf16"; run probe.sh; rc=$?
[ "$rc" != 0 ] && grep -q "no BF16 base" "$T/out"
check "probe.sh: refuses without the BF16 base" $?
run sft.sh -- --data x; rc=$?
[ "$rc" != 0 ] && grep -q "no BF16 base" "$T/out"
check "sft.sh: refuses without the BF16 base" $?

run dequant.sh MODEL_DIR="$T/none"; rc=$?
[ "$rc" != 0 ] && grep -q "no checkpoint" "$T/out"
check "dequant.sh: refuses without the checkpoint" $?

if [ "$fails" = 0 ]; then echo "all ok"; else echo "$fails failed"; exit 1; fi
