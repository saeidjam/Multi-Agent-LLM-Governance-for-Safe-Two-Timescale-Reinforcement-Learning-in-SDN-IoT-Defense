#!/usr/bin/env bash
set -euo pipefail

PREFIX="${TTGOV_PREFIX:-/opt/ttgov}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ $EUID -ne 0 ]]; then
  echo "run as root: sudo $0" >&2
  exit 1
fi

export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get install -y -q mininet openvswitch-switch openvswitch-common hping3 iputils-ping iproute2 net-tools \
  python3-numpy python3-yaml python3-venv python3-pip curl git ca-certificates

mkdir -p "$PREFIX" /var/log/ttgov

if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install --break-system-packages -q uv || python3 -m pip install -q uv
fi

uv python install 3.9
rm -rf "$PREFIX/ryu"
uv venv -q --seed -p 3.9 "$PREFIX/ryu"
"$PREFIX/ryu/bin/pip" install -q "setuptools<58" wheel "pbr<6"
PBR_VERSION=4.34 "$PREFIX/ryu/bin/pip" install -q --no-build-isolation "ryu==4.34" "eventlet==0.30.2" "dnspython<2.3"
"$PREFIX/ryu/bin/python" -c "from ryu import version; import ryu.app.wsgi; print('ryu', version)"

rm -rf "$PREFIX/agent"
python3 -m venv "$PREFIX/agent"
"$PREFIX/agent/bin/pip" install -q --upgrade pip
"$PREFIX/agent/bin/pip" install -q -e "$REPO[dev]"
"$PREFIX/agent/bin/python" -c "import ttgov; print('ttgov', ttgov.__version__)"

python3 -c "import mininet.net, numpy, yaml; print('mininet ok')"
echo "installed: ryu -> $PREFIX/ryu, agents -> $PREFIX/agent"
