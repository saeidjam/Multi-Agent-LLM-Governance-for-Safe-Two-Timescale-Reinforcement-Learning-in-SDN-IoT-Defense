#!/usr/bin/env bash
set -euo pipefail

PREFIX="${TTGOV_PREFIX:-/opt/ttgov}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG="${TTGOV_LOG_DIR:-/var/log/ttgov}"
RYU="${TTGOV_RYU_BIN:-$PREFIX/ryu/bin/ryu-manager}"
OF_PORT="${TTGOV_OF_PORT:-6653}"
API_PORT="${TTGOV_API_PORT:-8080}"
DATAPATH="${TTGOV_DATAPATH:-kernel}"
SWITCHES="${TTGOV_SWITCHES:-4}"
HOSTS="${TTGOV_HOSTS:-10}"
ATTACKERS="${TTGOV_ATTACKERS:-2}"
HORIZON="${TTGOV_HORIZON:-300}"
STEP="${TTGOV_STEP:-1.0}"

if [[ $EUID -ne 0 ]]; then
  echo "run as root: sudo $0" >&2
  exit 1
fi
mkdir -p "$LOG"

if ! ovs-vsctl show >/dev/null 2>&1; then
  /usr/share/openvswitch/scripts/ovs-ctl start --system-id=random || service openvswitch-switch start
fi
if [[ "$DATAPATH" == "kernel" ]] && ! lsmod 2>/dev/null | grep -q '^openvswitch'; then
  modprobe openvswitch 2>/dev/null || { echo "openvswitch kernel module unavailable, using userspace datapath"; DATAPATH=user; }
fi

pkill -f mininet_topo.py 2>/dev/null || true
pkill -f ryu-manager 2>/dev/null || true
mn -c >/dev/null 2>&1 || true

"$RYU" --ofp-tcp-listen-port "$OF_PORT" --wsapi-host 0.0.0.0 --wsapi-port "$API_PORT" "$REPO/sdn/ryu_ttgov.py" \
  >"$LOG/ryu.log" 2>&1 &
echo $! >"$LOG/ryu.pid"

for _ in $(seq 1 60); do
  curl -sf "http://127.0.0.1:$API_PORT/ttgov/telemetry" >/dev/null && break
  sleep 1
done
curl -sf "http://127.0.0.1:$API_PORT/ttgov/telemetry" >/dev/null || { echo "Ryu did not start, see $LOG/ryu.log" >&2; exit 1; }
echo "ryu up: openflow :$OF_PORT, rest http://127.0.0.1:$API_PORT/ttgov"

ARGS=(--controller 127.0.0.1 --port "$OF_PORT" --endpoint "http://127.0.0.1:$API_PORT/ttgov" --datapath "$DATAPATH"
      --switches "$SWITCHES" --hosts "$HOSTS" --attackers "$ATTACKERS" --horizon "$HORIZON" --step "$STEP")
if [[ "${1:-}" == "--cli" ]]; then
  exec python3 "$REPO/sdn/mininet_topo.py" "${ARGS[@]}" --cli
fi
MN_LOG="${MN_LOG:-info}" python3 "$REPO/sdn/mininet_topo.py" "${ARGS[@]}" >"$LOG/mininet.log" 2>&1 &
echo $! >"$LOG/mininet.pid"
for _ in $(seq 1 180); do
  grep -q "TTGOV_READY" "$LOG/mininet.log" 2>/dev/null && break
  sleep 1
done
grep "TTGOV_READY" "$LOG/mininet.log" || { echo "Mininet did not come up, see $LOG/mininet.log" >&2; exit 1; }
echo "mininet up: $SWITCHES edge switches x $HOSTS hosts, datapath=$DATAPATH, logs in $LOG"
