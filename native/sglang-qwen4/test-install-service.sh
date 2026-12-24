#!/usr/bin/env bash
# install-service.sh against stubs (no sudo, no systemd, no docker): `sudo` runs its
# command, `systemctl` records its calls (gb10-sglang active when NATIVE_ACTIVE=1), `docker`
# answers `info`. The unit goes to a temporary SYSTEMD_UNIT_DIR, service.env to a copy of
# this directory.
#   ./test-install-service.sh
# shellcheck disable=SC2319  # check takes the status of the test before it
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT
fails=0
check() { if [ "$2" = 0 ]; then echo "ok   $1"; else echo "FAIL $1"; fails=$((fails + 1)); fi; }

L="$T/lane"; mkdir -p "$L" "$T/units" "$T/bin"
cp "$HERE/install-service.sh" "$HERE/service.env.example" "$L/"
printf '#!/usr/bin/env bash\nexit 0\n' > "$L/serve.sh"; chmod +x "$L/serve.sh"
cat > "$T/bin/sudo" <<'EOF'
#!/usr/bin/env bash
exec "$@"
EOF
cat > "$T/bin/systemctl" <<'EOF'
#!/usr/bin/env bash
echo "$*" >> "$STUB/systemctl.log"
case "$1" in
  is-active|is-enabled) [ "${NATIVE_ACTIVE:-0}" = 1 ] && [ "${*: -1}" = gb10-sglang ] && exit 0; exit 3 ;;
esac
exit 0
EOF
cat > "$T/bin/docker" <<'EOF'
#!/usr/bin/env bash
[ "$1" = info ] && exit "${DOCKER_DOWN:-0}"
exit 0
EOF
chmod +x "$T/bin/"*

run() {  # run [VAR=value ...] -- [args]: the installer with the stubs; output in $T/out
  local envs=()
  while [ $# -gt 0 ] && [ "$1" != -- ]; do envs+=("$1"); shift; done
  [ "${1:-}" = -- ] && shift
  rm -f "$T/systemctl.log"
  env PATH="$T/bin:$PATH" STUB="$T" SYSTEMD_UNIT_DIR="$T/units" USER=andrew SUDO_USER= "${envs[@]}" \
    "$L/install-service.sh" "$@" > "$T/out" 2>&1
}
U="$T/units/gb10-sglang-qwen4.service"

run; rc=$?
[ "$rc" = 0 ] && [ -f "$U" ] && grep -qx "User=andrew" "$U" && grep -qx "WorkingDirectory=$L" "$U" &&
  grep -qx "ExecStart=$L/serve.sh" "$U" && grep -qx "EnvironmentFile=-$L/service.env" "$U" &&
  grep -qx "ExecStartPre=-$T/bin/docker rm -f gb10-sglang-qwen4" "$U" &&
  grep -qx "ExecStop=$T/bin/docker stop -t 60 gb10-sglang-qwen4" "$U" && grep -qx "Requires=docker.service" "$U" &&
  grep -qx "Restart=on-failure" "$U" && grep -qx "WantedBy=multi-user.target" "$U"
check "the unit: as the user, serve.sh from the lane, service.env, a stale container removed, docker stop" $?
cmp -s "$L/service.env" "$L/service.env.example" && grep -q "wrote $L/service.env" "$T/out"
check "service.env written from the example on the first install" $?
grep -qx "daemon-reload" "$T/systemctl.log" && grep -qx "enable gb10-sglang-qwen4" "$T/systemctl.log" &&
  grep -qx "restart gb10-sglang-qwen4" "$T/systemctl.log"
check "daemon-reload, enable, restart" $?
! grep -q "gb10-sglang.service" "$T/out"
check "no note when the native service is off" $?

echo "WEIGHTS=nvidia" > "$L/service.env"
run -- --no-start; rc=$?
[ "$rc" = 0 ] && [ "$(cat "$L/service.env")" = "WEIGHTS=nvidia" ] && ! grep -q "^restart" "$T/systemctl.log" &&
  grep -qx "enable gb10-sglang-qwen4" "$T/systemctl.log"
check "--no-start: enabled, not started; an existing service.env kept" $?

run NATIVE_ACTIVE=1; grep -q "sudo systemctl disable --now gb10-sglang" "$T/out"
check "a note when the native gb10-sglang service is active" $?

run CONTAINER_NAME=other; grep -qx "ExecStop=$T/bin/docker stop -t 60 other" "$U"
check "CONTAINER_NAME names the container" $?

run DOCKER_DOWN=1; rc=$?
[ "$rc" != 0 ] && grep -q "docker group" "$T/out"
check "refuses when docker does not answer for the user" $?

run USER=root; rc=$?
[ "$rc" != 0 ] && grep -q "as your own user" "$T/out"
check "refuses to run as root" $?

run -- --bogus; rc=$?
[ "$rc" = 2 ]
check "refuses an unknown argument" $?

run -- --uninstall; rc=$?
[ "$rc" = 0 ] && [ ! -f "$U" ] && [ -f "$L/service.env" ] && grep -qx "disable --now gb10-sglang-qwen4" "$T/systemctl.log"
check "--uninstall: disabled and stopped, the unit removed, service.env kept" $?

if [ "$fails" = 0 ]; then echo "test-install-service: all ok"; else echo "test-install-service: $fails failed"; exit 1; fi
