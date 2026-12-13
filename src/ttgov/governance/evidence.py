from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np

from ..metrics import binary_macro_f1, cvar
from ..types import ACTIONS
from .constitution import Constitution


def _r(x: float, k: int = 4) -> float:
    return float(round(float(x), k))


def _pct(x: np.ndarray, q: float) -> float:
    return _r(np.percentile(x, q)) if x.size else 0.0


def summarize_trace(trace: Sequence[Mapping[str, Any]], pi: Constitution, buffer: float, service_rate: float,
                    alpha: float = 0.9) -> Dict[str, Any]:
    if not trace:
        return {"steps": 0, "empty": True}
    n = len(trace[0]["executed"])
    T = len(trace)
    backlog = np.array([r["backlog"] for r in trace], float)
    util = np.array([r["util"] for r in trace], float)
    pin = np.array([r["pin"] for r in trace], float)
    pin_drop = np.array([r["pin_drop"] for r in trace], float)
    fm = np.array([r["flowmods"] for r in trace], float)
    mt = np.array([r["meters"] for r in trace], float)
    q = np.array([r["queue"] for r in trace], float)
    pr = np.array([r["pressure"] for r in trace], float)
    rtt = np.array([r["rtt"] for r in trace], float)
    lab = np.array([r["label"] for r in trace], int)
    exe = np.array([r["executed"] for r in trace], int)
    prop = np.array([r["proposed"] for r in trace], int)
    masked = np.array([r["masked"] for r in trace], bool)
    thr = np.array([r["throttled"] for r in trace], bool)
    coll = np.array([r["coll"] for r in trace], float)
    rew = np.array([r["reward"] for r in trace], float)
    g = np.array([r["g"] for r in trace], float)
    yhat = exe != 0
    per_switch = []
    for i in range(n):
        tp = int(np.sum((lab[:, i] == 1) & yhat[:, i]))
        fp = int(np.sum((lab[:, i] == 0) & yhat[:, i]))
        fn = int(np.sum((lab[:, i] == 1) & ~yhat[:, i]))
        tn = int(np.sum((lab[:, i] == 0) & ~yhat[:, i]))
        churn = int(np.sum(exe[1:, i] != exe[:-1, i])) if T > 1 else 0
        per_switch.append({
            "switch": i,
            "macro_f1": _r(binary_macro_f1(tp, fp, fn, tn)),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "queue_p95": _pct(q[:, i], 95),
            "queue_p99": _pct(q[:, i], 99),
            "overflow_steps": int(np.sum(q[:, i] >= 1.0)),
            "flow_pressure_p95": _pct(pr[:, i], 95),
            "packetin_p95": _pct(pin[:, i], 95),
            "flowmods_total": _r(fm[:, i].sum(), 2),
            "churn_rate": _r(churn / max(1, T - 1)),
            "collateral_mean": _r(coll[:, i].mean()),
        })
    fallbacks = Counter()
    for t in range(T):
        for i in range(n):
            if prop[t, i] != exe[t, i]:
                fallbacks[f"{ACTIONS[prop[t, i]].name}->{ACTIONS[exe[t, i]].name}"] += 1
    rules = Counter(rid for r in trace for rid in r.get("rules", []))
    budget = float(pi.chi.get("flowmod_budget", 1.0))
    fm_step = fm.sum(axis=1)
    loss = -rew.mean(axis=1)
    f1s = [s["macro_f1"] for s in per_switch]
    term = Counter(r["terminated"] for r in trace if r.get("terminated"))
    return {
        "steps": T,
        "switches": n,
        "operating_conditions": dict(sorted(Counter(r["scenario"] for r in trace).items())),
        "terminations": dict(term),
        "controller": {
            "service_rate_jobs_per_step": _r(service_rate),
            "buffer_jobs": _r(buffer),
            "backlog_mean": _r(backlog.mean()),
            "backlog_p95": _pct(backlog, 95),
            "backlog_max": _r(backlog.max()),
            "frac_above_backlog_soft": _r(np.mean(backlog >= pi.tau["backlog_soft"])),
            "frac_above_backlog_hard": _r(np.mean(backlog >= pi.tau["backlog_hard"])),
            "frac_near_saturation": _r(np.mean(backlog >= 0.95 * buffer)),
            "util_mean": _r(util.mean()),
            "util_p95": _pct(util, 95),
            "packetin_drop_total": _r(pin_drop.sum(), 3),
            "packetin_drop_steps": int(np.sum(pin_drop > 0)),
            "rule_delay_mean": _r(np.mean([r.get("rule_delay", 0.0) for r in trace])),
        },
        "actuation": {
            "flowmods_per_step_mean": _r(fm_step.mean()),
            "flowmods_per_step_p95": _pct(fm_step, 95),
            "flowmod_burst_steps": int(np.sum(fm_step >= 0.8 * budget)),
            "meters_total": _r(mt.sum(), 2),
            "masked_frac": _r(masked.mean()),
            "throttled_frac": _r(thr.mean()),
            "fallbacks": dict(fallbacks.most_common(8)),
            "rule_hits": dict(sorted(rules.items())),
            "executed_dist": {a.name: _r(np.mean(exe == int(a))) for a in ACTIONS},
            "proposed_dist": {a.name: _r(np.mean(prop == int(a))) for a in ACTIONS},
        },
        "qos": {
            "rtt_p50": _pct(rtt, 50),
            "rtt_p95": _pct(rtt, 95),
            "rtt_p99": _pct(rtt, 99),
            "queue_p95_max": _r(max(s["queue_p95"] for s in per_switch)),
        },
        "security": {
            "macro_f1_mean": _r(np.mean(f1s)),
            "macro_f1_worst": _r(np.min(f1s)),
            "false_positives": int(sum(s["fp"] for s in per_switch)),
            "false_negatives": int(sum(s["fn"] for s in per_switch)),
            "attack_steps_frac": _r(lab.mean()),
            "benign_collateral_mean": _r(coll.mean()),
        },
        "reward": {
            "mean": _r(rew.mean()),
            "components_mean": {k: _r(g[:, :, j].mean()) for j, k in enumerate(("sec", "lat", "ctrl", "cost"))},
            "cvar_loss": _r(cvar(loss, alpha)),
            "cvar_alpha": alpha,
        },
        "per_switch": per_switch,
    }
