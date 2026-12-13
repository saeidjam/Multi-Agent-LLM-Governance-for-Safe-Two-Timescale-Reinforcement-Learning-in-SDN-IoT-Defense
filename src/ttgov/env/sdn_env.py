from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..config import EnvConfig, TrafficConfig
from ..governance.constitution import Constitution
from ..governance.safety_filter import FilterDecision, SafetyFilter
from ..metrics import EpisodeStats
from ..types import ACTIONS, CONTROLLER_MEDIATED, FAMILIES, FLOWMOD_JOBS, KAPPA, METER_JOBS, N_ACTIONS, SEVERITY, Action
from .controller import ControllerMemory, FlowTable, RuleJob
from .traffic import Scenario, TrafficModel, TrafficSample, normalized_entropy

CONTAINMENT: Dict[Action, float] = {
    Action.ALLOW: 0.0,
    Action.ALERT: 0.0,
    Action.MIRROR: 0.0,
    Action.RATE_LIMIT: 0.6,
    Action.DROP_FLOW: 0.95,
    Action.QUARANTINE: 0.97,
}

MITIGATION_ENTRIES: Dict[Action, float] = {
    Action.ALLOW: 0.0,
    Action.ALERT: 0.0,
    Action.MIRROR: 1.0,
    Action.RATE_LIMIT: 2.0,
    Action.DROP_FLOW: 40.0,
    Action.QUARANTINE: 80.0,
}

OBS_BASE = ("rate", "queue", "proc", "flow_pressure", "entropy", "diversity", "packetin", "actuation")


@dataclass
class StepResult:
    obs: np.ndarray
    rewards: np.ndarray
    g: np.ndarray
    done: bool
    truncated: bool
    info: Dict[str, Any] = field(default_factory=dict)


class SDNIoTEnv:
    def __init__(self, env_cfg: EnvConfig, traffic_cfg: TrafficConfig, constitution: Optional[Constitution] = None,
                 safety: bool = True):
        self.cfg = env_cfg
        self.n = env_cfg.n_switches
        self.traffic = TrafficModel(traffic_cfg, self.n, env_cfg.hosts_per_switch, env_cfg.traffic_bins, env_cfg.horizon)
        self.ctrl = ControllerMemory(self.n, env_cfg.controller_service_rate, env_cfg.controller_service_cv,
                                     env_cfg.controller_buffer, env_cfg.rule_apply_delay_mean, env_cfg.dt)
        self.table = FlowTable(self.n, env_cfg.flow_table_capacity, env_cfg.flow_idle_timeout, env_cfg.dt)
        self.pi = constitution or Constitution()
        self.filter = SafetyFilter(enabled=safety)
        self.obs_dim = len(OBS_BASE) + 2 + 4 + N_ACTIONS + N_ACTIONS + 2
        self.rng = np.random.default_rng(0)
        self.trace: List[Dict[str, Any]] = []
        self.record_trace = True
        self._init_state()

    def _init_state(self) -> None:
        n = self.n
        self.t = 0
        self.q = np.zeros(n)
        self.rho = np.zeros(n)
        self.phi = np.zeros(n)
        self.rate = np.zeros(n)
        self.proc = np.zeros(n)
        self.entropy = np.zeros(n)
        self.diversity = np.zeros(n)
        self.rho_slow = np.zeros(n)
        self.div_slow = np.zeros(n)
        self.pressure = np.zeros(n)
        self.evicted = np.zeros(n)
        self.util = 0.0
        self.d = 0.0
        self.active: List[Optional[Action]] = [None] * n
        self.active_until = np.zeros(n, dtype=int)
        self.throttled = np.zeros(n)
        self._overload = 0
        self._overflow = np.zeros(n, dtype=int)
        self.stats = EpisodeStats(n)

    def set_constitution(self, pi: Constitution) -> None:
        self.pi = pi

    def sample_scenario(self, rng: np.random.Generator) -> Scenario:
        return self.traffic.sample_scenario(rng)

    def reset(self, scenario: Optional[Scenario] = None, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if scenario is None:
            scenario = self.traffic.sample_scenario(self.rng)
        self.scenario = scenario
        self.traffic.reset(scenario)
        self.ctrl.reset(scenario.seed + 1)
        self.table.reset()
        self.filter.reset()
        self._init_state()
        self.noise = np.random.default_rng(scenario.seed + 2)
        self.stats.scenario = scenario.type or "benign"
        return self.observe()

    def contexts(self) -> List[Dict[str, float]]:
        pending = float(self.ctrl.pending_count())
        return [
            {
                "backlog": float(self.d),
                "ctrl_util": float(self.util),
                "packetin": float(self.rho[i]),
                "flow_pressure": float(self.pressure[i]),
                "queue": float(self.q[i] / self.cfg.queue_capacity),
                "actuation": float(self.phi[i]),
                "entropy": float(self.entropy[i]),
                "diversity": float(self.diversity[i]),
                "rate": float(self.rate[i]),
                "pending_rules": pending,
            }
            for i in range(self.n)
        ]

    def global_context(self) -> Dict[str, float]:
        ctx = self.contexts()
        return {
            "backlog": float(self.d),
            "ctrl_util": float(self.util),
            "packetin": float(np.sum(self.rho)),
            "flow_pressure": float(np.max(self.pressure)),
            "queue": float(np.max(self.q) / self.cfg.queue_capacity),
            "actuation": float(np.mean(self.phi)),
            "entropy": float(np.mean([c["entropy"] for c in ctx])),
            "diversity": float(np.mean([c["diversity"] for c in ctx])),
            "rate": float(np.mean(self.rate)),
            "pending_rules": float(self.ctrl.pending_count()),
        }

    def masks(self) -> np.ndarray:
        return np.asarray([self.pi.mask_vector(c) for c in self.contexts()], dtype=np.float32)

    def observe(self) -> np.ndarray:
        c = self.cfg
        mu = c.controller_service_rate * c.dt
        bucket = np.floor(np.clip(self.d / c.controller_buffer, 0, 1) * 4) / 4
        pending = np.zeros(self.n)
        for i in range(self.n):
            pending[i] = 1.0 if self.ctrl.pending_for(i) is not None else 0.0
        masks = self.masks()
        phase = 2 * np.pi * (self.t % max(1, self.traffic.cfg.sensing_period)) / max(1, self.traffic.cfg.sensing_period)
        rows = []
        for i in range(self.n):
            act = np.zeros(N_ACTIONS)
            if self.active[i] is not None:
                act[int(self.active[i])] = 1.0
            rows.append(np.concatenate([
                [self.rate[i], self.q[i] / c.queue_capacity, self.proc[i], self.pressure[i], self.entropy[i],
                 self.diversity[i], self.rho[i] / mu, self.phi[i]],
                [self.rho_slow[i] / mu, self.div_slow[i]],
                [bucket, np.round(self.util, 1), self.throttled[i], pending[i]],
                act,
                masks[i],
                [np.sin(phase), np.cos(phase)],
            ]))
        return np.asarray(rows, dtype=np.float32)

    def step(self, proposed: Sequence[Action]) -> StepResult:
        c = self.cfg
        n = self.n
        t = self.t
        proposed = [Action(int(a)) for a in proposed]
        contexts = self.contexts()
        pending = [self.ctrl.pending_for(i) for i in range(n)]
        priority = [float(KAPPA[proposed[i]]) * (1.0 + self.rho[i] + self.rate[i]) for i in range(n)]
        decisions = self.filter(self.pi, proposed, contexts, self.active, pending, priority, t)
        executed = [d.executed for d in decisions]
        flowmods = np.zeros(n)
        meters = np.zeros(n)
        for i, a in enumerate(executed):
            if a in CONTROLLER_MEDIATED:
                if a == self.active[i]:
                    self.active_until[i] = t + c.rule_ttl
                elif a != pending[i]:
                    job = RuleJob(i, a, FLOWMOD_JOBS[a] + METER_JOBS[a], FLOWMOD_JOBS[a], METER_JOBS[a], t)
                    self.ctrl.enqueue(job)
                    flowmods[i] += FLOWMOD_JOBS[a]
                    meters[i] += METER_JOBS[a]
        for i in range(n):
            if self.active[i] is not None and t >= self.active_until[i]:
                self.active[i] = None
        sample = self.traffic.step()
        eff = np.zeros(n)
        coll = np.zeros(n)
        mal_rate = sample.attack_rate.copy()
        mal_new = sample.attack_new.copy()
        churn_jobs = np.zeros(n)
        mirror = np.zeros(n)
        for i in range(n):
            a = self.active[i]
            if a is None:
                continue
            strength = CONTAINMENT[a]
            fm = min(1.0, sample.flow_match + (0.1 if a == Action.QUARANTINE else 0.0))
            if sample.label[i]:
                eff[i] = strength * (0.5 + 0.5 * fm)
                mal_rate[i] = sample.attack_rate[i] * (1.0 - eff[i])
                mal_new[i] = sample.attack_new[i] * (1.0 - strength * fm)
                coll[i] = SEVERITY[a] * (1.0 - sample.precision) * 0.6
                if a == Action.DROP_FLOW:
                    churn_jobs[i] = 0.004 * sample.attack_new[i] * (1.0 - fm)
            else:
                coll[i] = SEVERITY[a] * (0.45 if sample.benign_burst[i] else 0.12)
            if a == Action.MIRROR:
                mirror[i] = 1.0
        for i, a in enumerate(executed):
            if a == Action.MIRROR:
                mirror[i] = 1.0
        evict_miss = 0.5 * self.evicted
        pin_msgs = sample.benign_new + mal_new + evict_miss
        pin_jobs = pin_msgs / c.packetin_per_job + churn_jobs
        flowmods += churn_jobs
        cstep = self.ctrl.step(pin_jobs)
        admit = cstep.packetin_admitted / max(1e-9, float(np.sum(pin_jobs)))
        admit = min(1.0, admit) if np.sum(pin_jobs) > 0 else 1.0
        for job in cstep.activated:
            if self.ctrl.pending_for(job.switch) is None or self.ctrl.pending_for(job.switch) == job.action:
                self.active[job.switch] = job.action
                self.active_until[job.switch] = self.ctrl.t + c.rule_ttl
        mit_entries = np.array([MITIGATION_ENTRIES[a] if a is not None else 0.0 for a in self.active])
        mit_entries += np.array([0.5 * sample.attack_new[i] if self.active[i] == Action.DROP_FLOW else 0.0 for i in range(n)])
        installs = (sample.benign_new + mal_new + evict_miss) * admit
        self.evicted, self.pressure = self.table.step(installs, mit_entries)
        self.d = cstep.backlog
        self.util = cstep.utilization
        mu_i = c.switch_service * (1.0 - c.mirror_overhead * mirror)
        burst = self.noise.lognormal(0.0, 0.25, n)
        lam = (sample.benign_rate * (1.0 - 0.8 * coll) + mal_rate) * burst
        delta = np.array([KAPPA[a] for a in executed]) * np.log1p(self.d) * c.delay_queue_scale
        q_prev = self.q.copy()
        self.q = np.clip(self.q + lam - mu_i + delta, 0.0, 1.2 * c.queue_capacity)
        overflow = self.q >= c.queue_capacity
        self._overflow = np.where(overflow, self._overflow + 1, 0)
        miss_frac = pin_msgs / (pin_msgs + 200.0)
        ctrl_delay = min(1.0, 2.0 * self.d / c.controller_buffer)
        rtt = (c.rtt_base_ms + c.rtt_queue_ms * self.q / c.queue_capacity + c.rtt_miss_ms * miss_frac * ctrl_delay
               + self.noise.normal(0.0, c.rtt_noise_ms, n))
        self.rate = (sample.benign_rate + sample.attack_rate)
        self.proc = self.rate / np.maximum(mu_i, 1e-6)
        self.rho = pin_jobs
        self.entropy = normalized_entropy(sample.bins)
        nz = (sample.bins > 0.01 * sample.bins.sum(axis=1, keepdims=True).clip(1e-9)).mean(axis=1)
        self.diversity = np.clip(0.5 * sample.port_diversity + 0.5 * nz, 0.0, 1.0)
        self.rho_slow = (1 - c.slow_ema) * self.rho_slow + c.slow_ema * self.rho
        self.div_slow = (1 - c.slow_ema) * self.div_slow + c.slow_ema * self.diversity
        mediated = np.array([1.0 if (a in CONTROLLER_MEDIATED and a != self.active[i]) else 0.0 for i, a in enumerate(executed)])
        self.phi = (1 - c.actuation_ema) * self.phi + c.actuation_ema * mediated
        self.throttled = np.array([1.0 if d.throttled else 0.0 for d in decisions])
        gctx = self.global_context()
        w = self.pi.weights(gctx)
        tail_tau = float(self.pi.tau.get("tail_backlog", 0.7))
        tail_pen = float(self.pi.chi.get("tail_penalty", 0.0))
        dn = self.d / c.controller_buffer
        drop_frac = cstep.packetin_dropped / max(1e-9, float(np.sum(pin_jobs))) if np.sum(pin_jobs) > 0 else 0.0
        issued = float(flowmods.sum() + meters.sum())
        g_ctrl = -(dn + 2.0 * drop_frac + max(0.0, issued / (c.controller_service_rate * c.dt) - 0.5)) \
            - tail_pen * 4.0 * max(0.0, dn - tail_tau) ** 2
        y = sample.label.astype(float)
        det = np.array([1.0 if a != Action.ALLOW else 0.0 for a in executed])
        fp = np.array([SEVERITY[a] + (0.08 if a in FAMILIES["monitoring"] else 0.0) for a in executed])
        g_sec = y * (0.35 * det + 0.65 * eff) - y * (1.0 - eff) * 0.25 - (1.0 - y) * fp
        g_lat = -(np.maximum(0.0, self.q - q_prev) / c.queue_capacity
                  + 0.5 * (rtt - c.rtt_base_ms) / (c.rtt_queue_ms + c.rtt_miss_ms) + overflow.astype(float))
        acost = self.pi.chi.get("action_cost", {})
        g_cost = -(coll + 0.05 * mirror + np.array([float(acost.get(a.name, 0.0)) + 0.03 * KAPPA[a] for a in executed]))
        g = np.stack([g_sec, g_lat, np.full(n, g_ctrl), g_cost], axis=1)
        wv = np.array([w["sec"], w["lat"], w["ctrl"], w["cost"]])
        rewards = g @ wv
        self._overload = self._overload + 1 if dn >= c.overload_backlog_frac else 0
        terminated = None
        if self._overload >= c.overload_patience:
            terminated = "controller_overload"
        elif (self._overflow >= c.queue_overflow_patience).any():
            terminated = "queue_overflow"
        self.t += 1
        truncated = self.t >= c.horizon and terminated is None
        self._account(sample, decisions, executed, rtt, coll, flowmods, meters, cstep, rewards)
        if terminated:
            self.stats.terminated = terminated
        info = {
            "t": t,
            "label": sample.label.copy(),
            "proposed": [int(a) for a in proposed],
            "executed": [int(a) for a in executed],
            "masked": [d.masked for d in decisions],
            "throttled": [d.throttled for d in decisions],
            "active_rules": [d.active_rules for d in decisions],
            "rtt": rtt,
            "backlog": self.d,
            "util": self.util,
            "packetin_msgs": pin_msgs,
            "packetin_dropped": cstep.packetin_dropped,
            "flowmods": flowmods,
            "meters": meters,
            "collateral": coll,
            "queue": self.q / c.queue_capacity,
            "pressure": self.pressure.copy(),
            "eff": eff,
            "weights": w,
            "scenario": self.scenario.type or "benign",
            "terminated": terminated,
            "rule_delay": cstep.mean_rule_delay,
        }
        if self.record_trace:
            self.trace.append(_trace_row(info, rewards, g))
        obs = self.observe()
        return StepResult(obs, rewards.astype(np.float32), g.astype(np.float32), terminated is not None, truncated, info)

    def _account(self, sample: TrafficSample, decisions: Sequence[FilterDecision], executed: Sequence[Action],
                 rtt: np.ndarray, coll: np.ndarray, flowmods: np.ndarray, meters: np.ndarray, cstep, rewards) -> None:
        st = self.stats
        st.steps += 1
        st.backlog.append(float(self.d))
        st.util.append(float(self.util))
        st.packetin_drops += float(cstep.packetin_dropped)
        st.packetin_total += float(cstep.packetin_dropped + cstep.packetin_admitted)
        st.rewards.append(float(np.mean(rewards)))
        if cstep.activated:
            st.rule_delay.append(cstep.mean_rule_delay)
        for i, s in enumerate(st.switches):
            y = int(sample.label[i])
            yhat = int(executed[i] != Action.ALLOW)
            s.tp += int(y and yhat)
            s.fp += int((not y) and yhat)
            s.fn += int(y and not yhat)
            s.tn += int((not y) and not yhat)
            s.rtt.append(float(rtt[i]))
            s.benign += float(sample.benign_rate[i])
            s.impacted += float(sample.benign_rate[i] * coll[i])
            s.flowmods += float(flowmods[i])
            s.meters += float(meters[i])
            s.masked += int(decisions[i].masked)
            s.throttled += int(decisions[i].throttled)
            s.actions[int(executed[i])] += 1
            s.proposed[int(decisions[i].proposed)] += 1
            if s.last is not None and s.last != int(executed[i]):
                s.churn += 1
            s.last = int(executed[i])

    def pop_trace(self) -> List[Dict[str, Any]]:
        tr, self.trace = self.trace, []
        return tr


def _trace_row(info: Dict[str, Any], rewards: np.ndarray, g: np.ndarray) -> Dict[str, Any]:
    return {
        "t": info["t"],
        "scenario": info["scenario"],
        "label": info["label"].tolist(),
        "proposed": info["proposed"],
        "executed": info["executed"],
        "masked": info["masked"],
        "throttled": info["throttled"],
        "rules": sorted({r for rs in info["active_rules"] for r in rs}),
        "rtt": np.round(info["rtt"], 3).tolist(),
        "backlog": round(float(info["backlog"]), 3),
        "util": round(float(info["util"]), 3),
        "pin": np.round(info["packetin_msgs"], 2).tolist(),
        "pin_drop": round(float(info["packetin_dropped"]), 3),
        "flowmods": np.round(info["flowmods"], 3).tolist(),
        "meters": np.round(info["meters"], 3).tolist(),
        "coll": np.round(info["collateral"], 4).tolist(),
        "queue": np.round(info["queue"], 4).tolist(),
        "pressure": np.round(info["pressure"], 4).tolist(),
        "reward": np.round(rewards, 4).tolist(),
        "g": np.round(g, 4).tolist(),
        "terminated": info["terminated"],
        "rule_delay": round(float(info["rule_delay"]), 3),
    }
