from __future__ import annotations

from enum import IntEnum
from typing import Dict, FrozenSet, Tuple


class Action(IntEnum):
    ALLOW = 0
    ALERT = 1
    MIRROR = 2
    RATE_LIMIT = 3
    DROP_FLOW = 4
    QUARANTINE = 5

    @classmethod
    def parse(cls, name: str) -> "Action":
        return cls[str(name).strip().upper()]


ACTIONS: Tuple[Action, ...] = tuple(Action)
N_ACTIONS: int = len(ACTIONS)

KAPPA: Dict[Action, float] = {
    Action.ALLOW: 0.00,
    Action.ALERT: 0.05,
    Action.MIRROR: 0.15,
    Action.RATE_LIMIT: 0.35,
    Action.DROP_FLOW: 0.65,
    Action.QUARANTINE: 0.90,
}

FAMILIES: Dict[str, FrozenSet[Action]] = {
    "passive": frozenset({Action.ALLOW, Action.ALERT}),
    "monitoring": frozenset({Action.ALERT, Action.MIRROR}),
    "containment": frozenset({Action.RATE_LIMIT, Action.DROP_FLOW, Action.QUARANTINE}),
    "controller_mediated": frozenset({Action.MIRROR, Action.RATE_LIMIT, Action.DROP_FLOW, Action.QUARANTINE}),
    "heavy": frozenset({Action.DROP_FLOW, Action.QUARANTINE}),
    "rule_install": frozenset({Action.DROP_FLOW, Action.QUARANTINE, Action.MIRROR}),
    "meter_install": frozenset({Action.RATE_LIMIT}),
}

ALWAYS_ADMISSIBLE: FrozenSet[Action] = frozenset({Action.ALLOW, Action.ALERT})

CONTROLLER_MEDIATED: FrozenSet[Action] = FAMILIES["controller_mediated"]

FLOWMOD_JOBS: Dict[Action, float] = {
    Action.ALLOW: 0.0,
    Action.ALERT: 0.0,
    Action.MIRROR: 1.0,
    Action.RATE_LIMIT: 1.0,
    Action.DROP_FLOW: 1.0,
    Action.QUARANTINE: 2.0,
}

METER_JOBS: Dict[Action, float] = {a: (1.0 if a == Action.RATE_LIMIT else 0.0) for a in ACTIONS}

SEVERITY: Dict[Action, float] = {
    Action.ALLOW: 0.0,
    Action.ALERT: 0.0,
    Action.MIRROR: 0.02,
    Action.RATE_LIMIT: 0.35,
    Action.DROP_FLOW: 1.0,
    Action.QUARANTINE: 0.8,
}

CONTEXT_KEYS: Tuple[str, ...] = (
    "backlog",
    "ctrl_util",
    "packetin",
    "flow_pressure",
    "queue",
    "actuation",
    "entropy",
    "diversity",
    "rate",
    "pending_rules",
)

ATTACK_TYPES: Tuple[str, ...] = (
    "saturation",
    "low_and_slow",
    "burst_idle",
    "mimicry",
    "correlated",
)
