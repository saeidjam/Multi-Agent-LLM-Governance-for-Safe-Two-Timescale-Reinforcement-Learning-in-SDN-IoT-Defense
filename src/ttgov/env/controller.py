from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from ..types import Action


@dataclass
class RuleJob:
    switch: int
    action: Action
    jobs: float
    flowmods: float
    meters: float
    issued_t: int
    remaining: float = field(init=False)
    served_t: Optional[int] = None
    activate_t: Optional[int] = None

    def __post_init__(self) -> None:
        self.remaining = float(self.jobs)


@dataclass
class ControllerStep:
    backlog: float
    packetin_backlog: float
    rule_backlog: float
    capacity: float
    served: float
    utilization: float
    packetin_dropped: float
    packetin_admitted: float
    activated: List[RuleJob]
    pending_rules: int
    mean_rule_delay: float


class ControllerMemory:
    def __init__(self, n_switches: int, service_rate: float, service_cv: float, buffer: float,
                 apply_delay_mean: float, dt: float):
        self.n = n_switches
        self.mu = float(service_rate)
        self.cv = float(service_cv)
        self.buffer = float(buffer)
        self.apply_delay_mean = float(apply_delay_mean)
        self.dt = float(dt)
        self.rng = np.random.default_rng(0)
        self.reset(0)

    def reset(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.packetin: float = 0.0
        self.queue: Deque[RuleJob] = deque()
        self.applying: List[RuleJob] = []
        self.t = 0
        self._delays: Deque[float] = deque(maxlen=64)

    @property
    def backlog(self) -> float:
        return self.packetin + sum(j.remaining for j in self.queue)

    def pending_for(self, switch: int) -> Optional[Action]:
        for j in reversed(self.applying):
            if j.switch == switch:
                return j.action
        for j in reversed(self.queue):
            if j.switch == switch:
                return j.action
        return None

    def pending_count(self) -> int:
        return len(self.queue) + len(self.applying)

    def enqueue(self, job: RuleJob) -> None:
        self.queue.append(job)

    def _capacity(self) -> float:
        mean = self.mu * self.dt
        shape = 1.0 / max(self.cv, 1e-3) ** 2
        return float(self.rng.gamma(shape, mean / shape))

    def step(self, packetin_jobs: np.ndarray) -> ControllerStep:
        arrivals = float(np.sum(packetin_jobs))
        room = max(0.0, self.buffer - self.backlog)
        admitted = min(arrivals, room)
        dropped = arrivals - admitted
        self.packetin += admitted
        cap = self._capacity()
        demand = self.backlog
        budget = cap
        rule_backlog = sum(j.remaining for j in self.queue)
        total = self.packetin + rule_backlog
        if total > 0:
            rule_share = budget * (rule_backlog / total)
            pin_share = budget - rule_share
        else:
            rule_share = pin_share = 0.0
        served_pin = min(self.packetin, pin_share)
        self.packetin -= served_pin
        spare = pin_share - served_pin
        rule_budget = rule_share + spare
        served_rules = 0.0
        while self.queue and rule_budget > 1e-9:
            job = self.queue[0]
            take = min(job.remaining, rule_budget)
            job.remaining -= take
            rule_budget -= take
            served_rules += take
            if job.remaining <= 1e-9:
                self.queue.popleft()
                job.served_t = self.t
                delay = int(self.rng.geometric(1.0 / max(1.0, self.apply_delay_mean)))
                job.activate_t = self.t + delay
                self.applying.append(job)
        if rule_budget > 1e-9 and self.packetin > 0:
            extra = min(self.packetin, rule_budget)
            self.packetin -= extra
            served_pin += extra
        activated = [j for j in self.applying if j.activate_t is not None and j.activate_t <= self.t]
        self.applying = [j for j in self.applying if j not in activated]
        for j in activated:
            self._delays.append(float(j.activate_t - j.issued_t) * self.dt)
        self.t += 1
        served = served_pin + served_rules
        return ControllerStep(
            backlog=self.backlog,
            packetin_backlog=self.packetin,
            rule_backlog=sum(j.remaining for j in self.queue),
            capacity=cap,
            served=served,
            utilization=float(min(1.0, (demand + 1e-9) / max(cap, 1e-9))),
            packetin_dropped=dropped,
            packetin_admitted=admitted,
            activated=activated,
            pending_rules=self.pending_count(),
            mean_rule_delay=float(np.mean(self._delays)) if self._delays else 0.0,
        )

    def snapshot(self) -> Dict[str, float]:
        return {
            "backlog": self.backlog,
            "packetin_backlog": self.packetin,
            "queued_rules": float(len(self.queue)),
            "applying_rules": float(len(self.applying)),
        }


class FlowTable:
    def __init__(self, n_switches: int, capacity: int, idle_timeout: float, dt: float):
        self.n = n_switches
        self.capacity = float(capacity)
        self.decay = float(np.exp(-dt / max(idle_timeout, 1e-6)))
        self.reset()

    def reset(self) -> None:
        self.forward = np.zeros(self.n)
        self.mitigation = np.zeros(self.n)

    def occupancy(self) -> np.ndarray:
        return self.forward + self.mitigation

    def pressure(self) -> np.ndarray:
        return np.clip(self.occupancy() / self.capacity, 0.0, 1.5)

    def step(self, installs: np.ndarray, mitigation_entries: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        self.forward = self.forward * self.decay + installs
        self.mitigation = mitigation_entries.astype(float)
        over = np.maximum(self.occupancy() - self.capacity, 0.0)
        evicted = np.minimum(over, self.forward)
        self.forward -= evicted
        return evicted, self.pressure()
