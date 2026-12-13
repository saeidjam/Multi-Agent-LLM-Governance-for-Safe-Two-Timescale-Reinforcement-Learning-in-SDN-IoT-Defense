from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

from ..types import ACTIONS, CONTROLLER_MEDIATED, FAMILIES, FLOWMOD_JOBS, METER_JOBS, Action
from .constitution import Constitution


@dataclass
class FilterDecision:
    proposed: Action
    executed: Action
    masked: bool
    throttled: bool
    active_rules: List[str] = field(default_factory=list)


class SafetyFilter:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._last_heavy: Dict[int, int] = {}

    def reset(self) -> None:
        self._last_heavy.clear()

    def nearest(self, pi: Constitution, proposed: Action, allowed: Sequence[Action]) -> Action:
        return min(allowed, key=lambda a: (pi.substitution_cost(a, proposed), int(a)))

    def __call__(
        self,
        pi: Constitution,
        proposals: Sequence[Action],
        contexts: Sequence[Mapping[str, float]],
        active: Sequence[Optional[Action]],
        pending: Sequence[Optional[Action]],
        priority: Sequence[float],
        t: int,
    ) -> List[FilterDecision]:
        n = len(proposals)
        if not self.enabled:
            return [FilterDecision(p, p, False, False) for p in proposals]
        out: List[Optional[FilterDecision]] = [None] * n
        cooldown = int(round(float(pi.chi.get("heavy_cooldown", 0.0))))
        for i in range(n):
            ctx = contexts[i]
            allowed = set(pi.admissible(ctx))
            if cooldown > 0 and t - self._last_heavy.get(i, -10**9) < cooldown:
                allowed -= set(FAMILIES["heavy"]) - ({active[i]} if active[i] is not None else set())
            p = proposals[i]
            if p in allowed:
                out[i] = FilterDecision(p, p, False, False, pi.active_rules(ctx))
            else:
                a = self.nearest(pi, p, sorted(allowed))
                out[i] = FilterDecision(p, a, True, False, pi.active_rules(ctx))
        fm_budget = float(pi.chi.get("flowmod_budget", 1e9))
        mt_budget = float(pi.chi.get("meter_budget", 1e9))
        order = list(np.argsort(-np.asarray(priority, dtype=float), kind="stable"))
        for i in order:
            d = out[i]
            a = d.executed
            needs = a in CONTROLLER_MEDIATED and a != active[i] and a != pending[i]
            if not needs:
                continue
            fm, mt = FLOWMOD_JOBS[a], METER_JOBS[a]
            if fm <= fm_budget + 1e-9 and mt <= mt_budget + 1e-9:
                fm_budget -= fm
                mt_budget -= mt
                continue
            allowed = set(pi.admissible(contexts[i]))
            cheap = [b for b in allowed if b not in CONTROLLER_MEDIATED or b == active[i] or b == pending[i]]
            b = self.nearest(pi, d.proposed, sorted(cheap))
            out[i] = FilterDecision(d.proposed, b, d.masked, True, d.active_rules)
        for i, d in enumerate(out):
            if d.executed in FAMILIES["heavy"] and d.executed != active[i]:
                self._last_heavy[i] = t
        return [d for d in out if d is not None]


def mask_matrix(pi: Constitution, contexts: Sequence[Mapping[str, float]]) -> np.ndarray:
    return np.asarray([pi.mask_vector(c) for c in contexts], dtype=np.float32)


def action_index(a: Action) -> int:
    return ACTIONS.index(a)
