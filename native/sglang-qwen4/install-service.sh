#!/usr/bin/env bash
# Install ./serve.sh (this directory: Qwen4-35B-A3B in LMSYS's qwen4 container) as a systemd
# service, gb10-sglang-qwen4.service. Needs sudo; run it as your own user.
#
#   ./install-service.sh                 install, enable at boot, start now
#   ./install-service.sh --no-start      install and enable only
#   ./install-service.sh --uninstall     stop, disable, remove the unit (service.env stays)
#
# The service runs ./serve.sh as you, from this checkout, with the knobs of config.sh. Its own
# settings go in service.env next to this script (VAR=value lines, the names of config.sh;
# created from service.env.example on the first install; not in git): edit it, then
# `sudo systemctl restart gb10-sglang-qwen4`. Logs: `journalctl -u gb10-sglang-qwen4 -f`.
#
# Docker: you must be able to run docker without sudo (the docker group). The container is
# named CONTAINER_NAME (gb10-sglang-qwen4); the unit removes a stale one before it starts and
# stops it with `docker stop` (SGLang gets SIGTERM, 60 s to finish). docker run runs under
# dockerd's cgroup, so a MemoryMax here would not bound the server; none is set.
#
# One model server at a time on this box (one pool of memory, port 8888): the native
# gb10-sglang.service (../scripts/install-service.sh) must be stopped; this script says so
# when it is active or enabled.
#
# SYSTEMD_UNIT_DIR (default /etc/systemd/system) is for the tests.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UNIT=gb10-sglang-qwen4
UNIT_DIR="${SYSTEMD_UNIT_DIR:-/etc/systemd/system}"
RUN_USER="${SUDO_USER:-$USER}"
ENV_FILE="$HERE/service.env"
CONTAINER="${CONTAINER_NAME:-gb10-sglang-qwen4}"
start=1 uninstall=0
for arg in "$@"; do
  case "$arg" in
    --no-start) start=0 ;;
    --uninstall) uninstall=1 ;;
    *) echo "usage: $0 [--no-start | --uninstall]" >&2; exit 2 ;;
  esac
done

[ "$RUN_USER" != root ] || { echo "run this as your own user (it calls sudo itself)" >&2; exit 1; }

if [ "$uninstall" = 1 ]; then
  sudo systemctl disable --now "$UNIT" 2>/dev/null || true
  sudo rm -f "$UNIT_DIR/$UNIT.service"
  sudo systemctl daemon-reload
  echo "removed $UNIT.service ($ENV_FILE kept)"
  exit 0
fi

DOCKER="$(command -v docker || true)"
[ -n "$DOCKER" ] || { echo "docker not found" >&2; exit 1; }
"$DOCKER" info >/dev/null 2>&1 || {
  echo "docker does not answer for $RUN_USER (the docker group? sudo usermod -aG docker $RUN_USER, then log in again)" >&2
  exit 1; }
if [ ! -f "$ENV_FILE" ]; then
  cp "$HERE/service.env.example" "$ENV_FILE"
  echo "wrote $ENV_FILE from service.env.example (the defaults; edit it to change the service)"
fi
if systemctl is-active --quiet gb10-sglang 2>/dev/null || systemctl is-enabled --quiet gb10-sglang 2>/dev/null; then
  echo "note: gb10-sglang.service (the native server) is active or enabled; one server at a time:" >&2
  echo "      sudo systemctl disable --now gb10-sglang" >&2
fi

sudo tee "$UNIT_DIR/$UNIT.service" >/dev/null <<EOF
[Unit]
Description=Qwen4-35B-A3B on SGLang (Docker, gb10 sglang-qwen4)
Requires=docker.service
After=docker.service network-online.target
Wants=network-online.target
# A config that cannot boot should stop, not loop: 3 tries per 30 minutes.
StartLimitIntervalSec=1800
StartLimitBurst=3

[Service]
Type=simple
User=$RUN_USER
WorkingDirectory=$HERE
EnvironmentFile=-$ENV_FILE
ExecStartPre=-$DOCKER rm -f $CONTAINER
ExecStart=$HERE/serve.sh
ExecStop=$DOCKER stop -t 60 $CONTAINER
Restart=on-failure
RestartSec=30
TimeoutStopSec=90

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable "$UNIT"
if [ "$start" = 1 ]; then
  sudo systemctl restart "$UNIT"
  echo "started. Follow the boot with: journalctl -u $UNIT -f"
  echo "ready when: curl -s http://127.0.0.1:\${PORT:-8888}/v1/models  (a few minutes: weights, then CUDA graphs)"
fi
