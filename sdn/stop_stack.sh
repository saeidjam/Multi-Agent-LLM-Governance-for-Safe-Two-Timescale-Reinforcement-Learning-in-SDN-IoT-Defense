#!/usr/bin/env bash
set -uo pipefail
pkill -f mininet_topo.py 2>/dev/null
pkill -f ryu-manager 2>/dev/null
sleep 1
mn -c >/dev/null 2>&1
echo "stack stopped"
