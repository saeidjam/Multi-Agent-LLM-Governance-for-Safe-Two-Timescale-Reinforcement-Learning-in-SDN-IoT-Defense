from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np

from .types import ACTIONS, N_ACTIONS


def binary_macro_f1(tp: float, fp: float, fn: float, tn: float) -> float:
    def f1(p_tp: float, p_fp: float, p_fn: float) -> float:
        d = 2 * p_tp + p_fp + p_fn
        return 1.0 if d == 0 else 2 * p_tp / d

    return 0.5 * (f1(tp, fp, fn) + f1(tn, fn, fp))


def cvar(losses: Sequence[float], alpha: float) -> float:
    x = np.sort(np.asarray(losses, dtype=float))
    if x.size == 0:
        return 0.0
    k = int(math.floor(alpha * x.size))
    tail = x[k:] if k < x.size else x[-1:]
    return float(tail.mean())


def rockafellar_uryasev(losses: Sequence[float], alpha: float) -> float:
    x = np.asarray(losses, dtype=float)
    if x.size == 0:
        return 0.0
    candidates = np.unique(x)
    vals = candidates + np.maximum(x[None, :] - candidates[:, None], 0.0).mean(axis=1) / (1.0 - alpha)
    return float(vals.min())


@dataclass
class SwitchStats:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    rtt: List[float] = field(default_factory=list)
    benign: float = 0.0
    impacted: float = 0.0
    flowmods: float = 0.0
    meters: float = 0.0
    masked: int = 0
    throttled: int = 0
    actions: np.ndarray = field(default_factory=lambda: np.zeros(N_ACTIONS, dtype=np.int64))
    proposed: np.ndarray = field(default_factory=lambda: np.zeros(N_ACTIONS, dtype=np.int64))
    churn: int = 0
    last: Optional[int] = None

    def f1(self) -> float:
        return binary_macro_f1(self.tp, self.fp, self.fn, self.tn)


@dataclass
class EpisodeStats:
    n: int
    steps: int = 0
    terminated: Optional[str] = None
    backlog: List[float] = field(default_factory=list)
    util: List[float] = field(default_factory=list)
    packetin_drops: float = 0.0
    packetin_total: float = 0.0
    rewards: List[float] = field(default_factory=list)
    rule_delay: List[float] = field(default_factory=list)
    scenario: Optional[str] = None
    switches: List[SwitchStats] = field(init=False)

    def __post_init__(self) -> None:
        self.switches = [SwitchStats() for _ in range(self.n)]

    def summary(self, buffer: float, alpha: float = 0.9) -> Dict[str, float]:
        f1s = [s.f1() for s in self.switches]
        rtts = np.concatenate([np.asarray(s.rtt) for s in self.switches]) if self.steps else np.zeros(1)
        benign = sum(s.benign for s in self.switches)
        impacted = sum(s.impacted for s in self.switches)
        b = np.asarray(self.backlog) if self.backlog else np.zeros(1)
        flowmods = sum(s.flowmods for s in self.switches)
        acts = sum(int(s.actions.sum()) for s in self.switches)
        out = {
            "steps": float(self.steps),
            "macro_f1": float(np.mean(f1s)),
            "worst_f1": float(np.min(f1s)),
            "rtt_p50": float(np.percentile(rtts, 50)),
            "rtt_p95": float(np.percentile(rtts, 95)),
            "rtt_p99": float(np.percentile(rtts, 99)),
            "disruption": float(100.0 * impacted / benign) if benign > 0 else 0.0,
            "flowmods": float(flowmods),
            "flowmods_per_step": float(flowmods / max(1, self.steps)),
            "meters": float(sum(s.meters for s in self.switches)),
            "backlog_mean": float(b.mean()),
            "backlog_p95": float(np.percentile(b, 95)),
            "backlog_max": float(b.max()),
            "d_ctrl": float(np.clip(b / buffer, 0, 1).mean()),
            "drop_rate": float(self.packetin_drops / self.packetin_total) if self.packetin_total > 0 else 0.0,
            "mask_rate": float(sum(s.masked for s in self.switches) / max(1, acts)),
            "throttle_rate": float(sum(s.throttled for s in self.switches) / max(1, acts)),
            "churn_rate": float(sum(s.churn for s in self.switches) / max(1, acts)),
            "return": float(np.sum(self.rewards)),
            "cvar_loss": cvar([-r for r in self.rewards], alpha),
            "rule_delay": float(np.mean(self.rule_delay)) if self.rule_delay else 0.0,
            "overload": 1.0 if self.terminated == "controller_overload" else 0.0,
            "queue_collapse": 1.0 if self.terminated == "queue_overflow" else 0.0,
        }
        for i, f in enumerate(f1s):
            out[f"f1_sw{i}"] = float(f)
        return out


def aggregate(rows: Iterable[Mapping[str, float]]) -> Dict[str, Dict[str, float]]:
    rows = list(rows)
    if not rows:
        return {}
    keys = sorted({k for r in rows for k in r if isinstance(r[k], (int, float))})
    out = {}
    for k in keys:
        v = np.asarray([r[k] for r in rows if k in r], dtype=float)
        out[k] = {
            "mean": float(v.mean()),
            "sd": float(v.std(ddof=1)) if v.size > 1 else 0.0,
            "min": float(v.min()),
            "max": float(v.max()),
            "n": int(v.size),
        }
    return out


def welch(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.size < 2 or b.size < 2:
        return {"t": float("nan"), "df": float("nan"), "p": float("nan"), "d": float("nan")}
    va, vb = a.var(ddof=1), b.var(ddof=1)
    se = math.sqrt(va / a.size + vb / b.size)
    t = (a.mean() - b.mean()) / se if se > 0 else float("nan")
    df = (va / a.size + vb / b.size) ** 2 / ((va / a.size) ** 2 / (a.size - 1) + (vb / b.size) ** 2 / (b.size - 1)) if se > 0 else float("nan")
    try:
        from scipy import stats

        p = float(2 * stats.t.sf(abs(t), df))
    except Exception:
        p = float("nan")
    sp = math.sqrt(((a.size - 1) * va + (b.size - 1) * vb) / (a.size + b.size - 2))
    d = (a.mean() - b.mean()) / sp if sp > 0 else float("nan")
    return {"t": float(t), "df": float(df), "p": p, "d": float(d)}


def pearson(x: Sequence[float], y: Sequence[float]) -> Dict[str, float]:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if x.size < 3 or x.std() == 0 or y.std() == 0:
        return {"r": float("nan"), "r2": float("nan")}
    r = float(np.corrcoef(x, y)[0, 1])
    return {"r": r, "r2": r * r}


def action_names() -> List[str]:
    return [a.name for a in ACTIONS]
