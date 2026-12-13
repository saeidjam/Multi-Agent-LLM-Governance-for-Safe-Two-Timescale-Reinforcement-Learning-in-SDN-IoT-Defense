#!/usr/bin/env bash
set -euo pipefail
/usr/share/openvswitch/scripts/ovs-ctl start --system-id=random >/dev/null 2>&1 || true
DATAPATH="${TTGOV_DATAPATH:-auto}"
if [[ "$DATAPATH" == "auto" ]]; then
  if modprobe openvswitch 2>/dev/null || lsmod 2>/dev/null | grep -q '^openvswitch'; then DATAPATH=kernel; else DATAPATH=user; fi
fi
mn -c >/dev/null 2>&1 || true
exec python3 /repo/sdn/mininet_topo.py --controller "${TTGOV_CONTROLLER:-ryu}" --port "${TTGOV_OF_PORT:-6653}" \
  --endpoint "${TTGOV_ENDPOINT:-http://ryu:8080/ttgov}" --datapath "$DATAPATH" "$@"
