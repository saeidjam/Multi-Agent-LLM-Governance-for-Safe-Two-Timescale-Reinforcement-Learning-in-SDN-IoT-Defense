from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .report import MODE_LABELS, collect, read_csv

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MODE_COLOR = {"static": SERIES[3], "ppo_only": SERIES[1], "constrained": SERIES[2], "proposed": SERIES[0]}
INK = "#2b2b2b"
MUTED = "#8a8a8a"
GRID = "#e6e6e6"
ACCEPT = SERIES[0]
REJECT = SERIES[1]


def _style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.size": 9,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.titlesize": 10,
        "axes.titleweight": "regular",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "lines.linewidth": 2.0,
        "axes.axisbelow": True,
    })


def _save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def _rolling(x: np.ndarray, w: int) -> np.ndarray:
    if x.size < w:
        return x
    k = np.ones(w) / w
    head = np.array([x[: i + 1].mean() for i in range(w - 1)])
    return np.concatenate([head, np.convolve(x, k, mode="valid")])


def stabilization(runs_by_label: Mapping[str, Sequence[Path]], out: Path, name: str = "stabilization",
                  window: int = 25) -> None:
    _style()
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for j, (label, paths) in enumerate(runs_by_label.items()):
        curves = [_rolling(np.asarray([r["steps"] for r in read_csv(p)], float), window) for p in paths]
        if not curves:
            continue
        L = min(len(c) for c in curves)
        arr = np.stack([c[:L] for c in curves])
        m, s = arr.mean(0), arr.std(0)
        x = np.arange(L)
        col = SERIES[j % len(SERIES)]
        ax.fill_between(x, m - s, m + s, color=col, alpha=0.15, linewidth=0)
        ax.plot(x, m, color=col, label=label)
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Steps per episode")
    ax.legend(loc="lower right")
    _save(fig, out, name)


def _eval_rows(data, mode) -> List[Dict[str, Any]]:
    return [r for e in data.get(mode, {}).values() for r in e["eval"]]


def ecdf(data, out: Path, key: str, xlabel: str, name: str) -> None:
    _style()
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for mode in [m for m in MODE_LABELS if m in data]:
        v = np.sort([r[key] for r in _eval_rows(data, mode)])
        ax.step(v, np.arange(1, v.size + 1) / v.size, where="post", color=MODE_COLOR[mode], label=MODE_LABELS[mode])
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Empirical CDF")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right", fontsize=7)
    _save(fig, out, name)


def per_switch(data, out: Path, mode: str = "proposed") -> None:
    rows = _eval_rows(data, mode)
    if not rows:
        return
    _style()
    keys = sorted(k for k in rows[0] if k.startswith("f1_sw"))
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    vals = [np.asarray([r[k] for r in rows]) for k in keys]
    ax.boxplot(vals, widths=0.45, showfliers=False, medianprops={"color": INK, "linewidth": 1.5},
               boxprops={"color": MUTED}, whiskerprops={"color": MUTED}, capprops={"color": MUTED})
    rng = np.random.default_rng(0)
    for j, v in enumerate(vals):
        ax.scatter(j + 1 + rng.uniform(-0.15, 0.15, v.size), v, s=10, color=MODE_COLOR[mode], alpha=0.55,
                   linewidths=0)
    ax.set_xticks(range(1, len(keys) + 1), [k.replace("f1_", "").upper() for k in keys])
    ax.set_ylabel("Macro-F1")
    _save(fig, out, "f1_per_switch")
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for j, k in enumerate(keys):
        ax.plot(np.arange(len(rows)), [r[k] for r in rows], marker="o", markersize=3, linewidth=1.0,
                color=SERIES[j % len(SERIES)], label=k.replace("f1_", "").upper())
    ax.set_xlabel("Evaluation episode")
    ax.set_ylabel("Macro-F1")
    ax.legend(ncol=len(keys), loc="lower center", fontsize=7)
    _save(fig, out, "f1_per_agent_episodes")


def tradeoff(data, out: Path, mode: str = "proposed") -> None:
    rows = _eval_rows(data, mode)
    if len(rows) < 3:
        return
    _style()
    f1 = np.asarray([r["macro_f1"] for r in rows])
    dis = np.asarray([r["disruption"] for r in rows])
    fm = np.asarray([r["flowmods"] for r in rows])
    rtt = np.asarray([r["rtt_p95"] for r in rows])
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    size = 12 + 80 * (fm - fm.min()) / max(1e-9, np.ptp(fm))
    ax.scatter(f1, dis, s=size, color=MODE_COLOR[mode], alpha=0.5, edgecolors="white", linewidths=0.8)
    ax.set_xlabel("Macro-F1")
    ax.set_ylabel("Disruption (%)")
    ax.set_title("Marker area ∝ FlowMods", loc="left", color=MUTED, fontsize=8)
    _save(fig, out, "tradeoff_f1_disruption")
    cuts = np.quantile(f1, [0, 1 / 3, 2 / 3, 1])
    names, means = [], []
    for j, nm in enumerate(["Low", "Medium", "High"]):
        sel = (f1 >= cuts[j]) & ((f1 <= cuts[j + 1]) if j == 2 else (f1 < cuts[j + 1]))
        if sel.any():
            names.append(nm)
            means.append(dis[sel].mean())
    fig, ax = plt.subplots(figsize=(3.8, 3.0))
    bars = ax.bar(names, means, color=MODE_COLOR[mode], width=0.55, edgecolor="white", linewidth=2)
    for b, v in zip(bars, means):
        ax.annotate(f"{v:.1f}", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom", color=INK, fontsize=8)
    ax.set_xlabel("Macro-F1 tercile")
    ax.set_ylabel("Mean disruption (%)")
    _save(fig, out, "tradeoff_stratified")
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    ax.scatter(fm, rtt, s=14, color=MODE_COLOR[mode], alpha=0.6, linewidths=0)
    if np.ptp(fm) > 0:
        a, b = np.polyfit(fm, rtt, 1)
        xs = np.linspace(fm.min(), fm.max(), 50)
        r = np.corrcoef(fm, rtt)[0, 1]
        ax.plot(xs, a * xs + b, color=INK, linewidth=1.2)
        ax.set_title(f"r = {r:.2f}, R² = {r * r:.2f}", loc="left", color=MUTED, fontsize=8)
    ax.set_xlabel("FlowMods per episode")
    ax.set_ylabel("RTT p95 (ms)")
    _save(fig, out, "coupling_flowmods_rtt")


def radar(data, out: Path) -> None:
    modes = [m for m in MODE_LABELS if m in data]
    if not modes:
        return
    _style()
    keys = [("macro_f1", "Macro-F1", True), ("worst_f1", "Worst-F1", True), ("rtt_p95", "RTT p95", False),
            ("disruption", "Disruption", False), ("flowmods_per_step", "FlowMods", False), ("d_ctrl", "Ctrl load", False)]
    vals = {m: [np.mean([r[k] for r in _eval_rows(data, m)]) for k, _, _ in keys] for m in modes}
    arr = np.asarray([vals[m] for m in modes])
    lo, hi = arr.min(0), arr.max(0)
    norm = (arr - lo) / np.where(hi - lo > 0, hi - lo, 1.0)
    for j, (_, _, up) in enumerate(keys):
        if not up:
            norm[:, j] = 1 - norm[:, j]
    ang = np.linspace(0, 2 * np.pi, len(keys), endpoint=False).tolist()
    fig = plt.figure(figsize=(4.4, 4.0))
    ax = fig.add_subplot(111, polar=True)
    for i, m in enumerate(modes):
        v = (0.1 + 0.9 * norm[i]).tolist()
        ax.plot(ang + ang[:1], v + v[:1], color=MODE_COLOR[m], label=MODE_LABELS[m])
        ax.fill(ang + ang[:1], v + v[:1], color=MODE_COLOR[m], alpha=0.08)
    ax.set_xticks(ang, [k[1] for k in keys], color=INK, fontsize=8)
    ax.set_yticklabels([])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=7)
    ax.set_title("Outer = better (min–max normalized)", color=MUTED, fontsize=8)
    _save(fig, out, "radar_profile")


def governance(data, out: Path, eps_f1: float, eps_rtt: float) -> None:
    rounds = [r for e in data.get("proposed", {}).values() for r in e.get("rounds", [])]
    ev = [r for r in rounds if r["status"] in ("accepted", "rejected") and r.get("delta_metrics")]
    if not rounds:
        return
    _style()
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    xs = np.arange(1, len(rounds) + 1)
    ys = {"accepted": 2, "rejected": 1}
    for st, col in (("accepted", ACCEPT), ("rejected", REJECT)):
        idx = [i for i, r in enumerate(rounds) if r["status"] == st]
        ax.scatter(xs[idx], [ys[st]] * len(idx), color=col, s=28, label=st.capitalize(), linewidths=0)
    other = [i for i, r in enumerate(rounds) if r["status"] not in ys]
    ax.scatter(xs[other], [0] * len(other), color=MUTED, s=18, label="Invalid / no change / unavailable", linewidths=0)
    ax.set_yticks([0, 1, 2], ["Other", "Rejected", "Accepted"])
    ax.set_xlabel("Reflection round")
    ax.grid(axis="y", visible=False)
    _save(fig, out, "governance_evolution")
    if not ev:
        return
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    xlo = min(-eps_f1 * 3, min(r["delta_metrics"]["F1"] for r in ev) - 0.005)
    xhi = max(eps_f1 * 3, max(r["delta_metrics"]["F1"] for r in ev) + 0.005)
    ylo = min(-0.5, min(r["delta_metrics"]["RTT_p95"] for r in ev) - 0.2)
    yhi = max(eps_rtt * 2, max(r["delta_metrics"]["RTT_p95"] for r in ev) + 0.2)
    ax.fill_between([-eps_f1, xhi], ylo, eps_rtt, color=ACCEPT, alpha=0.07, linewidth=0)
    ax.axvline(-eps_f1, color=MUTED, linewidth=1, linestyle="--")
    ax.axhline(eps_rtt, color=MUTED, linewidth=1, linestyle="--")
    for st, col, mk in (("accepted", ACCEPT, "o"), ("rejected", REJECT, "X")):
        sel = [r for r in ev if r["status"] == st]
        ax.scatter([r["delta_metrics"]["F1"] for r in sel], [r["delta_metrics"]["RTT_p95"] for r in sel], color=col,
                   marker=mk, s=40, label=f"{st.capitalize()} (n={len(sel)})", edgecolors="white", linewidths=0.8)
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ylo, yhi)
    ax.set_xlabel("ΔF1 (candidate − current)")
    ax.set_ylabel("ΔRTT p95 (ms)")
    ax.legend(loc="upper left", fontsize=7)
    _save(fig, out, "governance_gating")
    acc = [r for r in ev if r["status"] == "accepted" and r.get("M_k")]
    if not acc:
        return
    items = [("F1", "Mean F1", 1), ("worst_F1", "Worst-case F1", 1), ("D_ctrl", "Controller load", -1),
             ("disruption", "Disruption", -1), ("RTT_p95", "RTT p95", -1)]
    rel = []
    for k, _, _ in items:
        v = [100 * (r["M_cand"][k] - r["M_k"][k]) / abs(r["M_k"][k]) for r in acc if abs(r["M_k"].get(k, 0)) > 1e-9]
        rel.append(np.mean(v) if v else 0.0)
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    good = [(v * s) >= 0 for v, (_, _, s) in zip(rel, items)]
    bars = ax.barh([n for _, n, _ in items], rel, color=[ACCEPT if g else REJECT for g in good], height=0.55,
                   edgecolor="white", linewidth=2)
    for b, v in zip(bars, rel):
        ax.annotate(f"{v:+.1f}%", (v, b.get_y() + b.get_height() / 2), ha="left" if v >= 0 else "right",
                    va="center", color=INK, fontsize=8, xytext=(3 if v >= 0 else -3, 0), textcoords="offset points")
    ax.axvline(0, color=MUTED, linewidth=1)
    lo, hi = min(0.0, min(rel)), max(0.0, max(rel))
    pad = 0.35 * max(1e-6, hi - lo)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_xlabel("Mean relative change over accepted edits (%)")
    ax.invert_yaxis()
    _save(fig, out, "governance_benefit")


def all_figures(root: Path, out: Path, eps_f1: float = 0.01, eps_rtt: float = 1.0) -> List[str]:
    data = collect(root)
    out = Path(out)
    stabilization({MODE_LABELS[m]: sorted(Path(root, m).glob("seed_*/train_episodes.csv"))
                   for m in MODE_LABELS if m != "static" and list(Path(root, m).glob("seed_*/train_episodes.csv"))},
                  out, "stabilization_by_mode")
    ecdf(data, out, "macro_f1", "Macro-F1", "cdf_f1")
    ecdf(data, out, "rtt_p95", "RTT p95 (ms)", "cdf_rtt")
    per_switch(data, out)
    tradeoff(data, out)
    radar(data, out)
    governance(data, out, eps_f1, eps_rtt)
    return sorted(p.name for p in out.glob("*.png"))
