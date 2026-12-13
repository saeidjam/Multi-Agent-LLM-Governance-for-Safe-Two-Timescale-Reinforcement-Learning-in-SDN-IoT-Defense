from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import requests

from ..config import EnvConfig, TrafficConfig
from ..governance.constitution import Constitution
from ..governance.safety_filter import SafetyFilter
from ..metrics import EpisodeStats
from ..types import CONTROLLER_MEDIATED, FAMILIES, KAPPA, N_ACTIONS, SEVERITY, Action
from .sdn_env import StepResult, _trace_row
from .traffic import Scenario, TrafficModel

LINK_BYTES_PER_S = 12.5e6


class LiveSDNEnv:
    def __init__(self, env_cfg: EnvConfig, traffic_cfg: TrafficConfig, constitution: Optional[Constitution] = None,
                 safety: bool = True):
        self.cfg = env_cfg
        self.n = env_cfg.n_switches
        self.pi = constitution or Constitution()
        self.filter = SafetyFilter(enabled=safety)
        self.traffic = TrafficModel(traffic_cfg, self.n, env_cfg.hosts_per_switch, env_cfg.traffic_bins, env_cfg.horizon)
        self.obs_dim = 8 + 2 + 4 + N_ACTIONS + N_ACTIONS + 2
        self.url = env_cfg.live_endpoint.rstrip("/")
        self.http = requests.Session()
        self.record_trace = True
        self.trace: List[Dict[str, Any]] = []
        self.rng = np.random.default_rng(0)
        self._blank()

    def _blank(self) -> None:
        n = self.n
        self.t = 0
        self.tel: Dict[str, Any] = {}
        self.rate = np.zeros(n)
        self.q = np.zeros(n)
        self.rho = np.zeros(n)
        self.pressure = np.zeros(n)
        self.entropy = np.zeros(n)
        self.diversity = np.zeros(n)
        self.phi = np.zeros(n)
        self.rho_slow = np.zeros(n)
        self.div_slow = np.zeros(n)
        self.rtt = np.zeros(n)
        self.rtt_floor = np.full(n, np.inf)
        self.label = np.zeros(n, dtype=np.int8)
        self.d = 0.0
        self.util = 0.0
        self.active: List[Optional[Action]] = [None] * n
        self.pending: List[Optional[Action]] = [None] * n
        self.throttled = np.zeros(n)
        self.stats = EpisodeStats(n)

    def _get(self, path: str) -> Dict[str, Any]:
        r = self.http.get(self.url + path, timeout=5)
        r.raise_for_status()
        return r.json()

    def _post(self, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
        r = self.http.post(self.url + path, json=body, timeout=5)
        r.raise_for_status()
        return r.json()

    def set_constitution(self, pi: Constitution) -> None:
        self.pi = pi

    def sample_scenario(self, rng: np.random.Generator) -> Scenario:
        return self.traffic.sample_scenario(rng)

    def reset(self, scenario: Optional[Scenario] = None, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.scenario = scenario or self.traffic.sample_scenario(self.rng)
        self._post("/reset", {})
        self._blank()
        self.filter.reset()
        self._post("/scenario", {"scenario": self.scenario.to_dict()})
        self.stats.scenario = self.scenario.type or "benign"
        time.sleep(self.cfg.live_step_seconds)
        self._ingest(self._get("/telemetry"))
        return self.observe()

    def _ingest(self, tel: Dict[str, Any]) -> None:
        c = self.cfg
        self.tel = tel
        sw = tel.get("switches", {})
        dt = max(1e-3, float(tel.get("dt", c.live_step_seconds)))
        mu_events = c.controller_service_rate * c.packetin_per_job * dt
        pins, fms = 0.0, 0.0
        for i in range(self.n):
            s = sw.get(str(i + 1), {})
            pin = float(s.get("packetin", 0))
            pins += pin
            fms += float(s.get("flowmods", 0)) + float(s.get("meters", 0))
            self.rate[i] = float(s.get("bytes_per_s", 0.0)) / LINK_BYTES_PER_S
            self.rho[i] = pin / c.packetin_per_job
            self.pressure[i] = min(1.5, float(s.get("flow_entries", 0)) / max(1.0, float(s.get("flow_capacity", 1500))))
            self.entropy[i] = float(s.get("entropy", 0.0))
            self.diversity[i] = min(1.0, 0.5 * min(1.0, s.get("distinct_dports", 0) / 50.0)
                                    + 0.5 * min(1.0, s.get("distinct_dsts", 0) / c.traffic_bins))
            rtt = float(s.get("rtt_ms", 0.0))
            if rtt > 0:
                self.rtt[i] = rtt
                self.rtt_floor[i] = min(self.rtt_floor[i], rtt)
            floor = self.rtt_floor[i] if np.isfinite(self.rtt_floor[i]) else max(self.rtt[i], 1e-3)
            self.q[i] = float(np.clip((self.rtt[i] - floor) / (c.live_rtt_scale * max(floor, 0.1)), 0.0, 1.2))
            self.label[i] = int(s.get("label", 0))
            a = s.get("active")
            self.active[i] = Action.parse(a) if a else None
            if self.active[i] is not None and self.active[i] == self.pending[i]:
                self.pending[i] = None
        self.d = float(tel.get("backlog_events", 0.0)) / c.packetin_per_job + float(tel.get("pending_rules", 0))
        self.d = min(self.d, c.controller_buffer)
        self.util = float(min(1.0, (pins + fms * c.packetin_per_job) / max(1.0, mu_events)))
        self.rho_slow = (1 - c.slow_ema) * self.rho_slow + c.slow_ema * self.rho
        self.div_slow = (1 - c.slow_ema) * self.div_slow + c.slow_ema * self.diversity

    def contexts(self) -> List[Dict[str, float]]:
        pend = float(sum(p is not None for p in self.pending))
        return [{"backlog": self.d, "ctrl_util": self.util, "packetin": float(self.rho[i]),
                 "flow_pressure": float(self.pressure[i]), "queue": float(self.q[i]), "actuation": float(self.phi[i]),
                 "entropy": float(self.entropy[i]), "diversity": float(self.diversity[i]), "rate": float(self.rate[i]),
                 "pending_rules": pend} for i in range(self.n)]

    def global_context(self) -> Dict[str, float]:
        return {"backlog": self.d, "ctrl_util": self.util, "packetin": float(self.rho.sum()),
                "flow_pressure": float(self.pressure.max()), "queue": float(self.q.max()),
                "actuation": float(self.phi.mean()), "entropy": float(self.entropy.mean()),
                "diversity": float(self.diversity.mean()), "rate": float(self.rate.mean()),
                "pending_rules": float(sum(p is not None for p in self.pending))}

    def masks(self) -> np.ndarray:
        return np.asarray([self.pi.mask_vector(c) for c in self.contexts()], dtype=np.float32)

    def observe(self) -> np.ndarray:
        c = self.cfg
        mu = c.controller_service_rate * c.dt
        masks = self.masks()
        bucket = np.floor(np.clip(self.d / c.controller_buffer, 0, 1) * 4) / 4
        phase = 2 * np.pi * (self.t % 8) / 8
        rows = []
        for i in range(self.n):
            act = np.zeros(N_ACTIONS)
            if self.active[i] is not None:
                act[int(self.active[i])] = 1.0
            rows.append(np.concatenate([
                [self.rate[i], self.q[i], self.rate[i], self.pressure[i], self.entropy[i], self.diversity[i],
                 self.rho[i] / mu, self.phi[i]],
                [self.rho_slow[i] / mu, self.div_slow[i]],
                [bucket, np.round(self.util, 1), self.throttled[i], 1.0 if self.pending[i] is not None else 0.0],
                act, masks[i], [np.sin(phase), np.cos(phase)],
            ]))
        return np.asarray(rows, dtype=np.float32)

    def step(self, proposed: Sequence[Action]) -> StepResult:
        c = self.cfg
        n = self.n
        t = self.t
        proposed = [Action(int(a)) for a in proposed]
        prio = [float(KAPPA[proposed[i]]) * (1.0 + self.rho[i] + self.rate[i]) for i in range(n)]
        decisions = self.filter(self.pi, proposed, self.contexts(), self.active, self.pending, prio, t)
        executed = [d.executed for d in decisions]
        orders = {}
        for i, a in enumerate(executed):
            if a in CONTROLLER_MEDIATED and a != self.active[i] and a != self.pending[i]:
                orders[str(i + 1)] = a.name
                self.pending[i] = a
            elif a == self.active[i] and a in CONTROLLER_MEDIATED:
                orders[str(i + 1)] = a.name
        if orders:
            self._post("/actions", {"actions": orders})
        mediated = np.array([1.0 if (a in CONTROLLER_MEDIATED and a != self.active[i]) else 0.0
                             for i, a in enumerate(executed)])
        q_prev = self.q.copy()
        time.sleep(c.live_step_seconds)
        self._ingest(self._get("/telemetry"))
        self.phi = (1 - c.actuation_ema) * self.phi + c.actuation_ema * mediated
        self.throttled = np.array([1.0 if d.throttled else 0.0 for d in decisions])
        sw = self.tel.get("switches", {})
        flowmods = np.array([float(sw.get(str(i + 1), {}).get("flowmods", 0)) for i in range(n)])
        meters = np.array([float(sw.get(str(i + 1), {}).get("meters", 0)) for i in range(n)])
        y = self.label.astype(float)
        coll = np.array([SEVERITY[a] * (0.12 if not y[i] else 0.05) if a is not None else 0.0
                         for i, a in enumerate(self.active)])
        eff = np.array([0.9 * SEVERITY[a] if (a is not None and y[i]) else 0.0 for i, a in enumerate(self.active)])
        w = self.pi.weights(self.global_context())
        dn = self.d / c.controller_buffer
        g_ctrl = -(dn + max(0.0, (flowmods.sum() + meters.sum()) / (c.controller_service_rate * c.dt) - 0.5)) \
            - float(self.pi.chi.get("tail_penalty", 0.0)) * 4.0 * max(0.0, dn - self.pi.tau["tail_backlog"]) ** 2
        det = np.array([1.0 if a != Action.ALLOW else 0.0 for a in executed])
        fp = np.array([SEVERITY[a] + (0.08 if a in FAMILIES["monitoring"] else 0.0) for a in executed])
        g_sec = y * (0.35 * det + 0.65 * eff) - y * (1 - eff) * 0.25 - (1 - y) * fp
        g_lat = -(np.maximum(0.0, self.q - q_prev) + 0.5 * self.q)
        acost = self.pi.chi.get("action_cost", {})
        g_cost = -(coll + np.array([float(acost.get(a.name, 0.0)) + 0.03 * KAPPA[a] for a in executed]))
        g = np.stack([g_sec, g_lat, np.full(n, g_ctrl), g_cost], axis=1)
        rewards = g @ np.array([w["sec"], w["lat"], w["ctrl"], w["cost"]])
        self.t += 1
        truncated = self.t >= c.horizon
        st = self.stats
        st.steps += 1
        st.backlog.append(self.d)
        st.util.append(self.util)
        st.rewards.append(float(rewards.mean()))
        for i, s in enumerate(st.switches):
            yi, yh = int(y[i]), int(executed[i] != Action.ALLOW)
            s.tp += yi & yh
            s.fp += (1 - yi) & yh
            s.fn += yi & (1 - yh)
            s.tn += (1 - yi) & (1 - yh)
            s.rtt.append(float(self.rtt[i]))
            s.benign += 1.0
            s.impacted += float(coll[i])
            s.flowmods += float(flowmods[i])
            s.meters += float(meters[i])
            s.masked += int(decisions[i].masked)
            s.throttled += int(decisions[i].throttled)
            s.actions[int(executed[i])] += 1
            s.proposed[int(proposed[i])] += 1
        info = {"t": t, "label": self.label.copy(), "proposed": [int(a) for a in proposed],
                "executed": [int(a) for a in executed], "masked": [d.masked for d in decisions],
                "throttled": [d.throttled for d in decisions], "active_rules": [d.active_rules for d in decisions],
                "rtt": self.rtt.copy(), "backlog": self.d, "util": self.util, "packetin_msgs": self.rho * c.packetin_per_job,
                "packetin_dropped": 0.0, "flowmods": flowmods, "meters": meters, "collateral": coll, "queue": self.q.copy(),
                "pressure": self.pressure.copy(), "eff": eff, "weights": w, "scenario": self.stats.scenario,
                "terminated": None, "rule_delay": float(self.tel.get("rule_delay_s", 0.0))}
        if self.record_trace:
            self.trace.append(_trace_row(info, rewards, g))
        return StepResult(self.observe(), rewards.astype(np.float32), g.astype(np.float32), False, truncated, info)

    def pop_trace(self) -> List[Dict[str, Any]]:
        tr, self.trace = self.trace, []
        return tr
