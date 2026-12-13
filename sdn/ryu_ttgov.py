import json
import math
import os
import threading
import time
import zlib
from collections import Counter, defaultdict, deque

from ryu.app.wsgi import ControllerBase, Response, WSGIApplication, route
from ryu.base import app_manager
from ryu.controller import ofp_event
from ryu.controller.handler import CONFIG_DISPATCHER, DEAD_DISPATCHER, MAIN_DISPATCHER, set_ev_cls
from ryu.lib import hub
from ryu.lib.packet import ethernet, ether_types, ipv4, packet, tcp, udp
from ryu.ofproto import ofproto_v1_3

APP = "ttgov_app"
BASE = "/ttgov"
ACTIONS = ("ALLOW", "ALERT", "MIRROR", "RATE_LIMIT", "DROP_FLOW", "QUARANTINE")
FLOW_IDLE = 12
RULE_TTL = 24
MITIGATION_PRIORITY = 200
FORWARD_PRIORITY = 10
COOKIE_MIT = 0x7E57
BINS = 16


class Window:
    def __init__(self):
        self.reset()

    def reset(self):
        self.packetin = 0
        self.flowmods = 0
        self.meters = 0
        self.pairs = Counter()
        self.dports = set()
        self.dsts = set()
        self.srcs = Counter()
        self.new_flows = 0


class TTGovController(app_manager.RyuApp):
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]
    _CONTEXTS = {"wsgi": WSGIApplication}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        kwargs["wsgi"].register(TTGovRest, {APP: self})
        self.lock = threading.Lock()
        self.dps = {}
        self.mac_to_port = defaultdict(dict)
        self.win = defaultdict(Window)
        self.port_bytes = defaultdict(lambda: (0, 0.0))
        self.rate = defaultdict(float)
        self.flow_count = defaultdict(int)
        self.table_size = defaultdict(lambda: 1500)
        self.active = {}
        self.pending = {}
        self.delays = deque(maxlen=64)
        self.meter_ids = defaultdict(lambda: 1)
        self.labels = {}
        self.rtt = {}
        self.scenario = None
        self.scenario_seq = 0
        self.mirror_port = int(os.environ["TTGOV_MIRROR_PORT"]) if os.environ.get("TTGOV_MIRROR_PORT") else None
        self.quarantine_port = int(os.environ["TTGOV_QUARANTINE_PORT"]) if os.environ.get("TTGOV_QUARANTINE_PORT") else None
        self.served = 0
        self.t_last = time.time()
        self.monitor = hub.spawn(self._poll)

    def _send(self, dp, msg):
        dp.send_msg(msg)

    def _add_flow(self, dp, priority, match, actions, idle=0, hard=0, cookie=0, meter=None, track=True):
        ofp, parser = dp.ofproto, dp.ofproto_parser
        inst = []
        if meter is not None:
            inst.append(parser.OFPInstructionMeter(meter, ofp.OFPIT_METER))
        inst.append(parser.OFPInstructionActions(ofp.OFPIT_APPLY_ACTIONS, actions))
        mod = parser.OFPFlowMod(datapath=dp, priority=priority, match=match, instructions=inst, idle_timeout=idle,
                                hard_timeout=hard, cookie=cookie)
        self._send(dp, mod)
        if track:
            self.win[dp.id].flowmods += 1

    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def features(self, ev):
        dp = ev.msg.datapath
        ofp, parser = dp.ofproto, dp.ofproto_parser
        self._add_flow(dp, 0, parser.OFPMatch(), [parser.OFPActionOutput(ofp.OFPP_CONTROLLER, ofp.OFPCML_NO_BUFFER)],
                       track=False)

    @set_ev_cls(ofp_event.EventOFPStateChange, [MAIN_DISPATCHER, DEAD_DISPATCHER])
    def state(self, ev):
        dp = ev.datapath
        with self.lock:
            if ev.state == MAIN_DISPATCHER:
                self.dps[dp.id] = dp
            elif dp.id in self.dps:
                del self.dps[dp.id]

    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def packet_in(self, ev):
        msg = ev.msg
        dp = msg.datapath
        ofp, parser = dp.ofproto, dp.ofproto_parser
        in_port = msg.match["in_port"]
        pkt = packet.Packet(msg.data)
        eth = pkt.get_protocol(ethernet.ethernet)
        if eth is None or eth.ethertype == ether_types.ETH_TYPE_LLDP:
            return
        w = self.win[dp.id]
        w.packetin += 1
        self.served += 1
        ip = pkt.get_protocol(ipv4.ipv4)
        l4 = None
        if ip is not None:
            l4 = pkt.get_protocol(tcp.tcp) or pkt.get_protocol(udp.udp)
            dport = getattr(l4, "dst_port", 0) if l4 else 0
            w.pairs[zlib.crc32(f"{ip.src}>{ip.dst}".encode()) % BINS] += 1
            w.dports.add(dport)
            w.dsts.add(ip.dst)
            w.srcs[eth.src] += 1
            w.new_flows += 1
        self.mac_to_port[dp.id][eth.src] = in_port
        out_port = self.mac_to_port[dp.id].get(eth.dst, ofp.OFPP_FLOOD)
        actions = [parser.OFPActionOutput(out_port)]
        if out_port != ofp.OFPP_FLOOD:
            self._add_flow(dp, FORWARD_PRIORITY, self._flow_match(parser, in_port, eth, ip, l4), actions, idle=FLOW_IDLE)
        data = msg.data if msg.buffer_id == ofp.OFP_NO_BUFFER else None
        self._send(dp, parser.OFPPacketOut(datapath=dp, buffer_id=msg.buffer_id, in_port=in_port, actions=actions,
                                           data=data))

    def _flow_match(self, parser, in_port, eth, ip, l4):
        if ip is None:
            return parser.OFPMatch(in_port=in_port, eth_src=eth.src, eth_dst=eth.dst)
        kw = {"in_port": in_port, "eth_type": ether_types.ETH_TYPE_IP, "ipv4_src": ip.src, "ipv4_dst": ip.dst,
              "ip_proto": ip.proto}
        if isinstance(l4, tcp.tcp):
            kw.update(tcp_src=l4.src_port, tcp_dst=l4.dst_port)
        elif isinstance(l4, udp.udp):
            kw.update(udp_src=l4.src_port, udp_dst=l4.dst_port)
        return parser.OFPMatch(**kw)

    @set_ev_cls(ofp_event.EventOFPBarrierReply, MAIN_DISPATCHER)
    def barrier(self, ev):
        tag = self.pending.pop(ev.msg.xid, None)
        if tag is None:
            return
        dpid, action, t0 = tag
        self.delays.append(time.time() - t0)
        self.active[dpid] = (action, time.time() + RULE_TTL)

    @set_ev_cls(ofp_event.EventOFPPortStatsReply, MAIN_DISPATCHER)
    def port_stats(self, ev):
        dp = ev.msg.datapath
        tot = sum(s.tx_bytes + s.rx_bytes for s in ev.msg.body)
        prev, ts = self.port_bytes[dp.id]
        now = time.time()
        if ts > 0:
            self.rate[dp.id] = max(0.0, (tot - prev) / max(1e-3, now - ts))
        self.port_bytes[dp.id] = (tot, now)

    @set_ev_cls(ofp_event.EventOFPFlowStatsReply, MAIN_DISPATCHER)
    def flow_stats(self, ev):
        self.flow_count[ev.msg.datapath.id] = len(ev.msg.body)

    def _poll(self):
        while True:
            for dp in list(self.dps.values()):
                p = dp.ofproto_parser
                self._send(dp, p.OFPPortStatsRequest(dp, 0, dp.ofproto.OFPP_ANY))
                self._send(dp, p.OFPFlowStatsRequest(dp))
            hub.sleep(1.0)

    def _suspects(self, dpid, k=3):
        w = self.win[dpid]
        if not w.srcs:
            return []
        tot = sum(w.srcs.values())
        return [mac for mac, c in w.srcs.most_common(k) if c >= max(3, 0.2 * tot)]

    def apply(self, dpid, action):
        dp = self.dps.get(dpid)
        if dp is None or action not in ACTIONS:
            return {"dpid": dpid, "status": "skipped"}
        cur = self.active.get(dpid)
        if action in ("ALLOW", "ALERT"):
            return {"dpid": dpid, "status": "noop"}
        if cur and cur[0] == action and cur[1] > time.time():
            self.active[dpid] = (action, time.time() + RULE_TTL)
            return {"dpid": dpid, "status": "refreshed"}
        ofp, parser = dp.ofproto, dp.ofproto_parser
        suspects = self._suspects(dpid)
        if not suspects:
            return {"dpid": dpid, "status": "no_suspect"}
        meter = None
        if action == "RATE_LIMIT":
            meter = self.meter_ids[dpid]
            self.meter_ids[dpid] += 1
            band = parser.OFPMeterBandDrop(rate=200, burst_size=20)
            self._send(dp, parser.OFPMeterMod(dp, command=ofp.OFPMC_ADD, flags=ofp.OFPMF_KBPS, meter_id=meter,
                                              bands=[band]))
            self.win[dpid].meters += 1
        for mac in suspects:
            match = parser.OFPMatch(eth_src=mac)
            if action == "DROP_FLOW":
                acts = []
            elif action == "QUARANTINE":
                port = self.quarantine_port or ofp.OFPP_IN_PORT
                acts = [parser.OFPActionSetQueue(1), parser.OFPActionOutput(port)]
            elif action == "MIRROR":
                acts = [parser.OFPActionOutput(ofp.OFPP_NORMAL)]
                if self.mirror_port:
                    acts.append(parser.OFPActionOutput(self.mirror_port))
            else:
                acts = [parser.OFPActionOutput(ofp.OFPP_NORMAL)]
            self._add_flow(dp, MITIGATION_PRIORITY, match, acts, hard=RULE_TTL, cookie=COOKIE_MIT, meter=meter)
            if action == "QUARANTINE":
                self._add_flow(dp, MITIGATION_PRIORITY, parser.OFPMatch(eth_dst=mac), [], hard=RULE_TTL,
                               cookie=COOKIE_MIT)
        req = parser.OFPBarrierRequest(dp)
        dp.set_xid(req)
        self.pending[req.xid] = (dpid, action, time.time())
        self._send(dp, req)
        return {"dpid": dpid, "status": "issued", "suspects": suspects}

    def telemetry(self):
        now = time.time()
        dt = max(1e-3, now - self.t_last)
        self.t_last = now
        backlog = float(self.events.qsize()) if hasattr(self, "events") else 0.0
        out = {"time": now, "dt": dt, "backlog_events": backlog, "pending_rules": len(self.pending),
               "rule_delay_s": (sum(self.delays) / len(self.delays)) if self.delays else 0.0,
               "served_events": self.served, "switches": {}}
        self.served = 0
        for dpid in sorted(self.dps):
            w = self.win[dpid]
            tot = sum(w.pairs.values())
            ent = 0.0
            if tot > 0:
                ent = -sum((c / tot) * math.log(c / tot) for c in w.pairs.values() if c > 0) / math.log(BINS)
            act = self.active.get(dpid)
            out["switches"][str(dpid)] = {
                "packetin": w.packetin,
                "flowmods": w.flowmods,
                "meters": w.meters,
                "entropy": ent,
                "distinct_dports": len(w.dports),
                "distinct_dsts": len(w.dsts),
                "new_flows": w.new_flows,
                "bytes_per_s": self.rate[dpid],
                "flow_entries": self.flow_count[dpid],
                "flow_capacity": self.table_size[dpid],
                "active": act[0] if act and act[1] > now else None,
                "label": int(self.labels.get(str(dpid), 0)),
                "rtt_ms": float(self.rtt.get(str(dpid), 0.0)),
            }
            w.reset()
        return out

    def reset(self):
        for dp in list(self.dps.values()):
            ofp, parser = dp.ofproto, dp.ofproto_parser
            self._send(dp, parser.OFPFlowMod(datapath=dp, command=ofp.OFPFC_DELETE, out_port=ofp.OFPP_ANY,
                                             out_group=ofp.OFPG_ANY, cookie=COOKIE_MIT, cookie_mask=0xFFFFFFFFFFFFFFFF,
                                             table_id=ofp.OFPTT_ALL))
        self.active.clear()
        self.pending.clear()
        self.labels.clear()
        self.rtt.clear()
        for w in self.win.values():
            w.reset()


class TTGovRest(ControllerBase):
    def __init__(self, req, link, data, **config):
        super().__init__(req, link, data, **config)
        self.app = data[APP]

    def _json(self, obj, status=200):
        return Response(status=status, content_type="application/json", body=json.dumps(obj).encode("utf-8"))

    @route(APP, BASE + "/telemetry", methods=["GET"])
    def get_telemetry(self, req, **kw):
        return self._json(self.app.telemetry())

    @route(APP, BASE + "/actions", methods=["POST"])
    def post_actions(self, req, **kw):
        body = json.loads(req.body.decode("utf-8") or "{}")
        res = [self.app.apply(int(k), str(v).upper()) for k, v in body.get("actions", {}).items()]
        return self._json({"results": res})

    @route(APP, BASE + "/labels", methods=["POST"])
    def post_labels(self, req, **kw):
        body = json.loads(req.body.decode("utf-8") or "{}")
        self.app.labels.update({str(k): int(v) for k, v in body.get("labels", {}).items()})
        self.app.rtt.update({str(k): float(v) for k, v in body.get("rtt_ms", {}).items()})
        return self._json({"ok": True})

    @route(APP, BASE + "/scenario", methods=["GET"])
    def get_scenario(self, req, **kw):
        return self._json({"seq": self.app.scenario_seq, "scenario": self.app.scenario})

    @route(APP, BASE + "/scenario", methods=["POST"])
    def post_scenario(self, req, **kw):
        body = json.loads(req.body.decode("utf-8") or "{}")
        self.app.scenario = body.get("scenario")
        self.app.scenario_seq += 1
        return self._json({"seq": self.app.scenario_seq})

    @route(APP, BASE + "/reset", methods=["POST"])
    def post_reset(self, req, **kw):
        self.app.reset()
        return self._json({"ok": True})
