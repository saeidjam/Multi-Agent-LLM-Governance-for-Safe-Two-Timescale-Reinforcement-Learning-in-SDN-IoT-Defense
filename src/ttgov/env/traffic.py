from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from ..config import TrafficConfig
from ..types import ATTACK_TYPES

PROFILE: Dict[str, Dict[str, float]] = {
    "saturation": {"rate": 0.55, "new": 420.0, "ports": 0.35, "spread": 1.0, "precision": 0.90, "flow_match": 0.92},
    "low_and_slow": {"rate": 0.06, "new": 28.0, "ports": 0.95, "spread": 0.9, "precision": 0.74, "flow_match": 0.40},
    "burst_idle": {"rate": 0.70, "new": 300.0, "ports": 0.40, "spread": 0.8, "precision": 0.86, "flow_match": 0.85},
    "mimicry": {"rate": 0.38, "new": 150.0, "ports": 0.12, "spread": 0.15, "precision": 0.46, "flow_match": 0.60},
    "correlated": {"rate": 0.42, "new": 260.0, "ports": 0.30, "spread": 0.9, "precision": 0.88, "flow_match": 0.90},
}


@dataclass
class Scenario:
    type: Optional[str]
    intensity: float = 0.0
    sync_prob: float = 0.5
    switches: Union[str, List[int]] = "all"
    onset: float = 0.2
    duration: float = 0.6
    period: int = 24
    duty: float = 0.5
    seed: int = 0
    tag: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any], seed: int = 0) -> "Scenario":
        keys = {f for f in cls.__dataclass_fields__}
        kw = {k: v for k, v in d.items() if k in keys}
        kw.setdefault("seed", seed)
        return cls(**kw)

    def fingerprint(self) -> str:
        return hashlib.sha256(repr(sorted(self.to_dict().items())).encode()).hexdigest()[:12]


@dataclass
class TrafficSample:
    benign_rate: np.ndarray
    attack_rate: np.ndarray
    benign_new: np.ndarray
    attack_new: np.ndarray
    bins: np.ndarray
    port_diversity: np.ndarray
    label: np.ndarray
    benign_burst: np.ndarray
    attack_type: Optional[str]
    precision: float
    flow_match: float
    extras: Dict[str, Any] = field(default_factory=dict)


class TrafficModel:
    def __init__(self, cfg: TrafficConfig, n_switches: int, hosts_per_switch: int, bins: int, horizon: int):
        self.cfg = cfg
        self.n = n_switches
        self.hosts = hosts_per_switch
        self.B = bins
        self.T = horizon
        self.rng = np.random.default_rng(0)
        self.scenario = Scenario(type=None)
        self._burst_left = np.zeros(self.n, dtype=int)
        self._disc_left = np.zeros(self.n, dtype=int)
        self._phase = np.zeros(self.n)
        self._benign_profile = np.ones((self.n, self.B)) / self.B
        self._update_bin = 0
        self._targets = np.zeros(self.n, dtype=bool)
        self._window_active = np.zeros(self.n, dtype=bool)
        self._t = 0

    def sample_scenario(self, rng: np.random.Generator) -> Scenario:
        c = self.cfg
        if rng.random() > c.attack_prob:
            return Scenario(type=None, seed=int(rng.integers(2**31 - 1)), tag="benign")
        names = [k for k in ATTACK_TYPES if c.scenario_weights.get(k, 0.0) > 0]
        w = np.array([c.scenario_weights[k] for k in names], dtype=float)
        kind = names[int(rng.choice(len(names), p=w / w.sum()))]
        lo, hi = c.intensity_range
        if kind == "correlated":
            switches: Union[str, List[int]] = "all"
        else:
            k = int(rng.integers(1, self.n + 1))
            switches = sorted(int(x) for x in rng.choice(self.n, size=k, replace=False))
        return Scenario(
            type=kind,
            intensity=float(rng.uniform(lo, hi)),
            sync_prob=float(rng.uniform(*c.sync_prob_range)),
            switches=switches,
            onset=float(rng.uniform(*c.onset_range)),
            duration=float(rng.uniform(*c.duration_range)),
            period=int(rng.integers(c.burst_period_range[0], c.burst_period_range[1] + 1)),
            duty=float(rng.uniform(0.3, 0.6)),
            seed=int(rng.integers(2**31 - 1)),
            tag=kind,
        )

    def reset(self, scenario: Scenario) -> None:
        self.scenario = scenario
        self.rng = np.random.default_rng(scenario.seed)
        self._t = 0
        self._burst_left[:] = 0
        self._disc_left[:] = 0
        self._phase = self.rng.uniform(0, 2 * np.pi, size=self.n)
        alpha = np.full(self.B, 0.25)
        self._benign_profile = self.rng.dirichlet(alpha, size=self.n)
        self._update_bin = int(self.rng.integers(self.B))
        sw = scenario.switches
        if scenario.type is None:
            self._targets[:] = False
        elif sw == "all" or sw is None:
            self._targets[:] = True
        else:
            self._targets[:] = False
            for i in sw:
                if 0 <= int(i) < self.n:
                    self._targets[int(i)] = True
        self._window_active[:] = False

    def _attack_on(self, t: int) -> np.ndarray:
        s = self.scenario
        if s.type is None:
            return np.zeros(self.n, dtype=bool)
        start = int(s.onset * self.T)
        end = int(min(self.T, start + s.duration * self.T))
        if not (start <= t < end):
            return np.zeros(self.n, dtype=bool)
        on = self._targets.copy()
        if s.type == "burst_idle":
            phase = (t - start) % max(2, s.period)
            if phase >= max(1, int(s.duty * s.period)):
                return np.zeros(self.n, dtype=bool)
            if phase == 0:
                self._window_active = self.rng.random(self.n) < max(s.sync_prob, 0.25)
            return on & self._window_active
        if s.type == "correlated":
            if (t - start) % 16 == 0:
                joint = self.rng.random() < s.sync_prob
                self._window_active[:] = joint or self.rng.random() < 0.5
            return on & self._window_active
        if s.type == "mimicry":
            return on & (self._burst_left > 0) | (on & (self.rng.random(self.n) < 0.08 * s.sync_prob))
        return on

    def step(self) -> TrafficSample:
        c = self.cfg
        rng = self.rng
        t = self._t
        n = self.n
        s = self.scenario
        starting = (self._burst_left == 0) & (rng.random(n) < c.sync_burst_prob)
        if starting.any() and rng.random() < 0.6:
            starting |= rng.random(n) < 0.5
        self._burst_left = np.where(starting, c.sync_burst_len, np.maximum(self._burst_left - 1, 0))
        burst = self._burst_left > 0
        if s.type == "mimicry" and t % 64 == 0 and t > 0:
            forced = self._targets & (rng.random(n) < s.sync_prob)
            self._burst_left = np.where(forced, c.sync_burst_len, self._burst_left)
            burst = self._burst_left > 0
        diurnal = np.sin(2 * np.pi * t / max(1, self.T) + self._phase)
        benign_rate = np.clip(
            c.benign_rate + c.benign_rate_jitter * diurnal + rng.normal(0, 0.02, n) + c.sync_burst_gain * burst,
            0.02,
            None,
        )
        periodic = (t % max(1, c.sensing_period)) == 0
        benign_new = rng.poisson(c.background_flows, n).astype(float)
        if periodic:
            benign_new += rng.binomial(self.hosts, 0.35, n)
        benign_new += burst * rng.poisson(self.hosts * c.sync_burst_flows * rng.lognormal(0.0, 0.5, n))
        disc_start = (self._disc_left == 0) & (rng.random(n) < c.discovery_prob)
        self._disc_left = np.where(disc_start, c.discovery_len, np.maximum(self._disc_left - 1, 0))
        disc = self._disc_left > 0
        benign_new += disc * rng.poisson(c.discovery_flows * rng.lognormal(0.0, 0.4, n))
        bins = self._benign_profile * (benign_rate[:, None] * 100.0)
        bins[:, self._update_bin] += burst * 120.0
        bins += disc[:, None] * rng.dirichlet(np.full(self.B, 2.0), size=n) * 60.0
        on = self._attack_on(t)
        attack_rate = np.zeros(n)
        attack_new = np.zeros(n)
        ports = np.clip(0.08 + 0.04 * rng.standard_normal(n) + disc * rng.uniform(0.4, 0.8, n), 0, 1)
        precision, flow_match = 1.0, 1.0
        if s.type is not None:
            prof = PROFILE[s.type]
            precision, flow_match = prof["precision"], prof["flow_match"]
            scale = s.intensity * (1.0 + 0.15 * rng.standard_normal(n))
            scale = np.clip(scale, 0.0, None)
            attack_rate = on * prof["rate"] * scale
            attack_new = on * rng.poisson(np.maximum(prof["new"] * scale, 0.0))
            if s.type == "mimicry":
                attack_bins = np.zeros((n, self.B))
                attack_bins[:, self._update_bin] = attack_rate * 100.0 * (1 - prof["spread"])
                attack_bins += (attack_rate * 100.0 * prof["spread"])[:, None] * self._benign_profile
            else:
                spread = rng.dirichlet(np.full(self.B, 4.0 * prof["spread"] + 0.05), size=n)
                attack_bins = spread * (attack_rate * 100.0)[:, None]
            bins = bins + attack_bins
            ports = np.where(on, np.clip(prof["ports"] + 0.05 * rng.standard_normal(n), 0, 1), ports)
        self._t += 1
        return TrafficSample(
            benign_rate=benign_rate,
            attack_rate=attack_rate,
            benign_new=benign_new,
            attack_new=attack_new.astype(float),
            bins=bins,
            port_diversity=ports,
            label=(attack_rate > 1e-6).astype(np.int8),
            benign_burst=burst.astype(np.int8),
            attack_type=s.type,
            precision=precision,
            flow_match=flow_match,
        )


def normalized_entropy(counts: np.ndarray) -> np.ndarray:
    counts = np.asarray(counts, dtype=float)
    B = counts.shape[-1]
    tot = counts.sum(axis=-1, keepdims=True)
    p = np.divide(counts, tot, out=np.zeros_like(counts), where=tot > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.where(p > 0, p * np.log(p), 0.0).sum(axis=-1)
    out = h / np.log(B)
    return np.where(tot[..., 0] > 0, out, 0.0)


def campaign_scenarios(specs: Sequence[Dict[str, Any]], base_seed: int, n_switches: int) -> List[Scenario]:
    out = []
    for j, spec in enumerate(specs):
        d = dict(spec)
        d.setdefault("onset", 0.1)
        d.setdefault("duration", 0.8)
        sw = d.get("switches", "all")
        if isinstance(sw, list):
            d["switches"] = sorted({int(x) for x in sw if 0 <= int(x) < n_switches}) or "all"
        out.append(Scenario.from_dict(d, seed=base_seed + 7919 * j))
    return out
