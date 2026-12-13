import argparse
import json
import os
import random
import re
import socket
import sys
import threading
import time
import urllib.request
from pathlib import Path

from functools import partial

from mininet.cli import CLI
from mininet.link import TCLink
from mininet.log import setLogLevel
from mininet.net import Mininet
from mininet.node import OVSSwitch, RemoteController
from mininet.topo import Topo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ttgov.config import TrafficConfig
from ttgov.env.traffic import Scenario, TrafficModel


class SDNIoTTopo(Topo):
    def build(self, n_switches=4, hosts_per_switch=10, attackers_per_switch=2, bw=100, delay="1ms"):
        core = self.addSwitch("s99", dpid="%016x" % 99, protocols="OpenFlow13")
        server = self.addHost("srv", ip="10.0.0.250/16")
        update = self.addHost("upd", ip="10.0.0.251/16")
        self.addLink(server, core, bw=bw * 10, delay=delay)
        self.addLink(update, core, bw=bw * 10, delay=delay)
        for i in range(n_switches):
            sw = self.addSwitch(f"s{i + 1}", dpid="%016x" % (i + 1), protocols="OpenFlow13")
            self.addLink(sw, core, bw=bw, delay=delay)
            for j in range(hosts_per_switch):
                role = "a" if j < attackers_per_switch else "h"
                h = self.addHost(f"{role}{i + 1}x{j}", ip=f"10.0.{i + 1}.{j + 10}/16")
                self.addLink(h, sw, bw=10, delay=delay)


def http(endpoint, path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(endpoint + path, data=data, headers={"Content-Type": "application/json"},
                                 method="POST" if payload is not None else "GET")
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read().decode() or "{}")


class TrafficDriver(threading.Thread):
    def __init__(self, net, endpoint, n_switches, hosts_per_switch, horizon, step_s):
        super().__init__(daemon=True)
        self.net = net
        self.endpoint = endpoint
        self.n = n_switches
        self.hosts = hosts_per_switch
        self.T = horizon
        self.step_s = step_s
        self.model = TrafficModel(TrafficConfig(), n_switches, hosts_per_switch, 16, horizon)
        self.seq = -1
        self.stop_flag = False

    def _hosts(self, i, role):
        return [h for h in self.net.hosts if h.name.startswith(f"{role}{i + 1}x")]

    def _rtt(self, i):
        h = self._hosts(i, "h")[0]
        out = h.cmd("ping -c1 -W1 10.0.0.250")
        m = re.search(r"time=([\d.]+)", out)
        return float(m.group(1)) if m else 1000.0

    def _benign(self, i, new_flows, burst):
        hs = self._hosts(i, "h")
        dst = "10.0.0.251" if burst else "10.0.0.250"
        for _ in range(int(min(new_flows, 60))):
            h = random.choice(hs)
            port = random.choice([5683, 1883, 8883, 443])
            h.cmd(f"hping3 --udp -p {port} -s {random.randint(20000, 60000)} -c 1 -q {dst} >/dev/null 2>&1 &")

    def _attack(self, i, kind, new_flows):
        hs = self._hosts(i, "a")
        if not hs:
            return
        a = random.choice(hs)
        n = int(max(1, new_flows))
        gap = max(200, int(self.step_s * 1e6 / n))
        if kind in ("saturation", "correlated", "burst_idle"):
            a.cmd(f"timeout {self.step_s} hping3 -S -p 80 --rand-source -i u{gap} -c {n} -q 10.0.0.250 >/dev/null 2>&1 &")
        elif kind == "low_and_slow":
            a.cmd(f"timeout {self.step_s} hping3 -S -p ++1 -i u{gap} -c {n} -q 10.0.0.250 >/dev/null 2>&1 &")
        elif kind == "mimicry":
            a.cmd(f"timeout {self.step_s} hping3 --udp -p 443 -s ++20000 -i u{gap} -c {n} -q 10.0.0.251 >/dev/null 2>&1 &")

    def run(self):
        dpids = [str(i + 1) for i in range(self.n)]
        while not self.stop_flag:
            try:
                sc = http(self.endpoint, "/scenario")
            except OSError:
                time.sleep(1)
                continue
            if sc.get("seq", -1) == self.seq or not sc.get("scenario"):
                time.sleep(0.5)
                continue
            self.seq = sc["seq"]
            spec = sc["scenario"]
            self.model.reset(Scenario.from_dict(spec, seed=int(spec.get("seed", 0))))
            for _ in range(self.T):
                t0 = time.time()
                s = self.model.step()
                for i in range(self.n):
                    self._benign(i, s.benign_new[i], bool(s.benign_burst[i]))
                    if s.label[i]:
                        self._attack(i, s.attack_type, s.attack_new[i])
                labels = {dpids[i]: int(s.label[i]) for i in range(self.n)}
                rtt = {dpids[i]: self._rtt(i) for i in range(self.n)}
                try:
                    http(self.endpoint, "/labels", {"labels": labels, "rtt_ms": rtt})
                    cur = http(self.endpoint, "/scenario")
                    if cur.get("seq") != self.seq:
                        break
                except OSError:
                    pass
                time.sleep(max(0.0, self.step_s - (time.time() - t0)))


def wait_for(endpoint, timeout=120.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            http(endpoint, "/telemetry")
            return True
        except OSError:
            time.sleep(1.0)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=6653)
    ap.add_argument("--endpoint", default="http://127.0.0.1:8080/ttgov")
    ap.add_argument("--switches", type=int, default=4)
    ap.add_argument("--hosts", type=int, default=10)
    ap.add_argument("--attackers", type=int, default=2)
    ap.add_argument("--horizon", type=int, default=300)
    ap.add_argument("--step", type=float, default=1.0)
    ap.add_argument("--datapath", choices=["kernel", "user"], default=os.environ.get("TTGOV_DATAPATH", "kernel"))
    ap.add_argument("--cli", action="store_true")
    args = ap.parse_args()
    setLogLevel(os.environ.get("MN_LOG", "info"))
    if not wait_for(args.endpoint):
        raise SystemExit(f"controller REST endpoint not reachable: {args.endpoint}")
    ctrl_ip = socket.gethostbyname(args.controller)
    topo = SDNIoTTopo(args.switches, args.hosts, args.attackers)
    switch = partial(OVSSwitch, datapath=args.datapath, protocols="OpenFlow13")
    net = Mininet(topo=topo, switch=switch, link=TCLink, autoSetMacs=True, waitConnected=True,
                  controller=lambda name: RemoteController(name, ip=ctrl_ip, port=args.port))
    net.start()
    for h in net.hosts:
        h.cmd("sysctl -w net.ipv6.conf.all.disable_ipv6=1 >/dev/null")
    loss = net.pingAll(timeout=1)
    print(f"TTGOV_READY loss={loss:.1f}%", flush=True)
    drv = TrafficDriver(net, args.endpoint, args.switches, args.hosts, args.horizon, args.step)
    drv.start()
    try:
        if args.cli:
            CLI(net)
        else:
            while True:
                time.sleep(5)
    except KeyboardInterrupt:
        pass
    finally:
        drv.stop_flag = True
        net.stop()


if __name__ == "__main__":
    main()
