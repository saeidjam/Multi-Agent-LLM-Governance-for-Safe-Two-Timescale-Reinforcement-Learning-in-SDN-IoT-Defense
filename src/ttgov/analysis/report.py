from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np

from ..metrics import pearson, welch

MODE_LABELS = {
    "static": "Static threshold mitigation",
    "ppo_only": "PPO-only",
    "constrained": "Constrained PPO without governance",
    "proposed": "Proposed",
}


def read_csv(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for r in rows:
        d: Dict[str, Any] = {}
        for k, v in r.items():
            try:
                d[k] = float(v)
            except (TypeError, ValueError):
                d[k] = v
        out.append(d)
    return out


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def collect(root: Path) -> Dict[str, Dict[int, Dict[str, Any]]]:
    root = Path(root)
    data: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for mode_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for seed_dir in sorted(mode_dir.glob("seed_*")):
            seed = int(seed_dir.name.split("_")[1])
            entry: Dict[str, Any] = {}
            if (seed_dir / "eval_episodes.csv").exists():
                entry["eval"] = read_csv(seed_dir / "eval_episodes.csv")
            if (seed_dir / "train_episodes.csv").exists():
                entry["train"] = read_csv(seed_dir / "train_episodes.csv")
            entry["rounds"] = read_jsonl(seed_dir / "governance" / "governance_rounds.jsonl")
            if entry.get("eval"):
                data.setdefault(mode_dir.name, {})[seed] = entry
    return data


def _seed_means(runs: Mapping[int, Mapping[str, Any]], key: str) -> np.ndarray:
    return np.asarray([np.mean([r[key] for r in e["eval"]]) for e in runs.values()], float)


def system_table(data: Mapping[str, Mapping[int, Mapping[str, Any]]]) -> Dict[str, Dict[str, float]]:
    table: Dict[str, Dict[str, float]] = {}
    for mode in [m for m in MODE_LABELS if m in data]:
        runs = data[mode]
        row = {}
        for key, name in (("macro_f1", "Macro-F1"), ("worst_f1", "Worst-F1"), ("rtt_p95", "RTT p95 (ms)"),
                          ("disruption", "Disruption (%)"), ("flowmods_per_step", "FlowMods/step"),
                          ("d_ctrl", "D_ctrl"), ("cvar_loss", "CVaR loss"), ("steps", "Episode length")):
            v = _seed_means(runs, key)
            row[name] = float(v.mean())
            row[name + " SD"] = float(v.std(ddof=1)) if v.size > 1 else 0.0
        row["seeds"] = float(len(runs))
        table[mode] = row
    if "proposed" in table:
        f = table["proposed"]["Macro-F1"]
        for mode, row in table.items():
            if mode != "proposed":
                row["Relative Macro-F1 improvement (%)"] = 100.0 * (f - row["Macro-F1"]) / row["Macro-F1"]
    return table


def paired_contrast(data: Mapping[str, Mapping[int, Mapping[str, Any]]], a: str, b: str,
                    keys: Sequence[str] = ("macro_f1", "worst_f1", "rtt_p95", "disruption")) -> Dict[str, Dict[str, float]]:
    if a not in data or b not in data:
        return {}
    seeds = sorted(set(data[a]) & set(data[b]))
    out = {}
    for k in keys:
        diffs = []
        for s in seeds:
            ea = {int(r["episode"]): r[k] for r in data[a][s]["eval"]}
            eb = {int(r["episode"]): r[k] for r in data[b][s]["eval"]}
            common = sorted(set(ea) & set(eb))
            diffs.append(np.mean([ea[j] - eb[j] for j in common]))
        d = np.asarray(diffs, float)
        if d.size >= 2:
            se = d.std(ddof=1) / np.sqrt(d.size)
            try:
                from scipy import stats

                tcrit = float(stats.t.ppf(0.975, d.size - 1))
                p = float(2 * stats.t.sf(abs(d.mean() / se), d.size - 1)) if se > 0 else float("nan")
            except Exception:
                tcrit, p = 2.776, float("nan")
            out[k] = {"mean_diff": float(d.mean()), "ci95_lo": float(d.mean() - tcrit * se),
                      "ci95_hi": float(d.mean() + tcrit * se), "p": p, "dz": float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else float("nan"),
                      "n_seeds": int(d.size)}
        elif d.size == 1:
            out[k] = {"mean_diff": float(d[0]), "n_seeds": 1}
    return out


def per_switch_table(runs: Mapping[int, Mapping[str, Any]]) -> Dict[str, Dict[str, float]]:
    rows = [r for e in runs.values() for r in e["eval"]]
    keys = sorted(k for k in rows[0] if k.startswith("f1_sw"))
    out = {}
    for k in keys:
        v = np.asarray([r[k] for r in rows], float)
        out[k.replace("f1_", "").upper()] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)), "min": float(v.min()),
                                             "max": float(v.max())}
    means = [v["mean"] for v in out.values()]
    allf = np.asarray([[r[k] for k in keys] for r in rows], float)
    out["_robustness"] = {
        "mean_f1_all_agents": float(allf.mean()),
        "avg_worst_agent_f1": float(allf.min(axis=1).mean()),
        "mean_worst_gap": float(allf.mean() - allf.min(axis=1).mean()),
        "std_across_agents": float(allf.std()),
        "best_vs_worst_switch_mean": float(max(means) - min(means)),
        "min_observed_switch_f1": float(allf.min()),
    }
    return out


def tradeoff_bins(runs: Mapping[int, Mapping[str, Any]], n_bins: int = 3) -> Dict[str, Any]:
    rows = [r for e in runs.values() for r in e["eval"]]
    f1 = np.asarray([r["macro_f1"] for r in rows], float)
    cuts = np.quantile(f1, np.linspace(0, 1, n_bins + 1))
    names = ["Low", "Medium", "High"] if n_bins == 3 else [f"Q{j + 1}" for j in range(n_bins)]
    out: Dict[str, Any] = {"bins": {}}
    for j in range(n_bins):
        lo, hi = cuts[j], cuts[j + 1]
        sel = [r for r in rows if (lo <= r["macro_f1"] <= hi if j == n_bins - 1 else lo <= r["macro_f1"] < hi)]
        if not sel:
            continue
        out["bins"][names[j]] = {
            "n": len(sel),
            "mean_f1": float(np.mean([r["macro_f1"] for r in sel])),
            "disruption": float(np.mean([r["disruption"] for r in sel])),
            "rtt_p95": float(np.mean([r["rtt_p95"] for r in sel])),
            "flowmods": float(np.mean([r["flowmods"] for r in sel])),
        }
    out["flowmods_vs_rtt_p95"] = pearson([r["flowmods"] for r in rows], [r["rtt_p95"] for r in rows])
    return out


def rtt_stats(root: Path, mode: str = "proposed") -> Dict[str, float]:
    vals: List[float] = []
    for p in Path(root, mode).glob("seed_*/eval_episodes.csv"):
        vals += [r["rtt_p50"] for r in read_csv(p)]
    if not vals:
        return {}
    v = np.asarray(vals, float)
    from scipy import stats

    return {"median": float(np.median(v)), "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)),
            "inter_decile": float(np.percentile(v, 90) - np.percentile(v, 10)), "skewness": float(stats.skew(v))}


def gating_stats(runs: Mapping[int, Mapping[str, Any]]) -> Dict[str, Any]:
    rounds = [r for e in runs.values() for r in e.get("rounds", [])]
    status: Dict[str, int] = {}
    for r in rounds:
        status[r["status"]] = status.get(r["status"], 0) + 1
    evaluated = [r for r in rounds if r["status"] in ("accepted", "rejected")]
    acc = [r for r in evaluated if r["status"] == "accepted"]
    rej = [r for r in evaluated if r["status"] == "rejected"]

    def col(rs, k):
        return [float(r["delta_metrics"][k]) for r in rs if r.get("delta_metrics")]

    out: Dict[str, Any] = {"rounds": len(rounds), "status": status, "evaluated": len(evaluated),
                           "accepted": len(acc), "rejected": len(rej),
                           "hard_safety_violations": {"accepted": sum(1 for r in acc if r.get("safe") is False),
                                                      "rejected": sum(1 for r in rej if r.get("safe") is False)}}
    for k in ("F1", "RTT_p95", "D_ctrl", "FlowMods", "DropRate"):
        a, b = col(acc, k), col(rej, k)
        out[k] = {
            "accepted_mean": float(np.mean(a)) if a else float("nan"),
            "accepted_std": float(np.std(a, ddof=1)) if len(a) > 1 else float("nan"),
            "rejected_mean": float(np.mean(b)) if b else float("nan"),
            "rejected_std": float(np.std(b, ddof=1)) if len(b) > 1 else float("nan"),
            "welch": welch(a, b),
        }
    benefit = {}
    for k, name in (("F1", "mean_f1"), ("worst_F1", "worst_f1"), ("D_ctrl", "controller_load"),
                    ("disruption", "disruption"), ("RTT_p95", "rtt_p95")):
        rel = []
        for r in acc:
            mk, mc = r.get("M_k", {}), r.get("M_cand", {})
            if k in mk and k in mc and abs(mk[k]) > 1e-9:
                rel.append(100.0 * (mc[k] - mk[k]) / abs(mk[k]))
        benefit[name] = float(np.mean(rel)) if rel else float("nan")
    out["accepted_relative_change_pct"] = benefit
    comps: Dict[str, int] = {}
    for r in acc:
        for c, v in (r.get("components") or {}).items():
            comps[c] = comps.get(c, 0) + int(v)
    out["accepted_components"] = comps
    return out


def build_report(root: Path) -> Dict[str, Any]:
    data = collect(root)
    rep: Dict[str, Any] = {"modes": sorted(data), "system": system_table(data)}
    if "proposed" in data:
        rep["per_switch"] = per_switch_table(data["proposed"])
        rep["tradeoff"] = tradeoff_bins(data["proposed"])
        rep["rtt"] = rtt_stats(root)
        rep["governance"] = gating_stats(data["proposed"])
        rep["paired_vs_constrained"] = paired_contrast(data, "proposed", "constrained")
        rep["paired_vs_ppo_only"] = paired_contrast(data, "proposed", "ppo_only")
    return rep


def markdown(rep: Mapping[str, Any]) -> str:
    lines = ["# Results", ""]
    sys_t = rep.get("system", {})
    if sys_t:
        modes = [m for m in MODE_LABELS if m in sys_t]
        metrics = [k for k in next(iter(sys_t.values())) if k != "seeds"]
        lines.append("| Metric | " + " | ".join(MODE_LABELS[m] for m in modes) + " |")
        lines.append("|---|" + "---|" * len(modes))
        for k in metrics:
            vals = []
            for m in modes:
                v = sys_t[m].get(k)
                vals.append("–" if v is None else f"{v:.4g}")
            lines.append(f"| {k} | " + " | ".join(vals) + " |")
        lines.append("")
    for sec in ("per_switch", "tradeoff", "rtt", "governance", "paired_vs_constrained", "paired_vs_ppo_only"):
        if sec in rep:
            lines += [f"## {sec}", "", "```json", json.dumps(rep[sec], indent=2, sort_keys=True), "```", ""]
    return "\n".join(lines)
