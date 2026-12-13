from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path
from typing import List, Sequence

from .config import load_config
from .governance.llm_client import load_dotenv
from .trainer import MODES, run


def _cfg(args):
    return load_config(args.config or [], args.set or [])


def _job(payload):
    cfgs, overrides, mode, seed, root, verbose = payload
    cfg = load_config(cfgs, overrides)
    res = run(cfg, mode, seed, Path(root), verbose=verbose)
    return {"mode": mode, "seed": seed, "governance": res["governance"], "episodes": len(res["rows"])}


def cmd_train(args) -> None:
    cfg = _cfg(args)
    root = Path(args.out or cfg.experiment.out_dir) / cfg.experiment.name
    res = run(cfg, args.mode, args.seed, root)
    print(json.dumps({"mode": args.mode, "seed": args.seed, "governance": res["governance"]}, indent=2))


def cmd_experiment(args) -> None:
    cfg = _cfg(args)
    root = Path(args.out or cfg.experiment.out_dir) / cfg.experiment.name
    modes = args.modes or list(MODES)
    seeds = args.seeds if args.seeds is not None else list(cfg.experiment.seeds)
    jobs = [(args.config or [], args.set or [], m, s, str(root), args.workers <= 1) for m in modes for s in seeds]
    if args.workers <= 1:
        out = [_job(j) for j in jobs]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(args.workers) as pool:
            out = pool.map(_job, jobs, chunksize=1)
    print(json.dumps(out, indent=2))


def cmd_report(args) -> None:
    from .analysis.report import build_report, markdown
    from .governance.audit import dumps

    rep = build_report(Path(args.root))
    Path(args.root, "report.json").write_text(dumps(rep, indent=2))
    md = markdown(rep)
    Path(args.root, "report.md").write_text(md)
    print(md)


def cmd_figures(args) -> None:
    from .analysis.plots import all_figures

    cfg = _cfg(args)
    names = all_figures(Path(args.root), Path(args.out or Path(args.root) / "figures"), cfg.governance.eps_f1,
                        cfg.governance.eps_rtt)
    print("\n".join(names))


def cmd_clip_sweep(args) -> None:
    from .analysis.plots import stabilization

    base = _cfg(args)
    root = Path(args.out or base.experiment.out_dir) / f"{base.experiment.name}_clip"
    labels = {0.30: "Fast (ε=0.30)", 0.20: "Best Performance (ε=0.20)", 0.10: "Stable (ε=0.10)"}
    series = {}
    seeds = args.seeds if args.seeds is not None else list(base.experiment.seeds)
    for eps in args.clips:
        overrides = list(args.set or []) + [f"ppo.clip={eps}"]
        cfg = load_config(args.config or [], overrides)
        paths = []
        for s in seeds:
            sub = root / f"clip_{eps:.2f}"
            run(cfg, args.mode, s, sub)
            paths.append(sub / args.mode / f"seed_{s}" / "train_episodes.csv")
        series[labels.get(round(eps, 2), f"ε={eps:.2f}")] = paths
    for name, paths in series.items():
        stabilization({name: paths}, root / "figures", "stabilization_" + name.split(" ")[0].lower())
    stabilization(series, root / "figures", "stabilization_clip_overlay")


def cmd_check(args) -> None:
    from .governance.constitution import Constitution, hard_safety
    from .governance.llm_client import LLMClient

    cfg = _cfg(args)
    pi = Constitution.from_dict(json.loads(Path(args.constitution).read_text())) if args.constitution else Constitution()
    rep = hard_safety(pi, cfg.env.controller_service_rate, cfg.env.dt, cfg.env.controller_buffer)
    client = LLMClient(cfg.governance.llm)
    print(json.dumps({"constitution": pi.digest(), "hard_safety": rep.safe, "violations": rep.violations,
                      "probes": rep.probes, "llm_provider": cfg.governance.llm.provider,
                      "llm_model": cfg.governance.llm.model, "llm_available": client.available()}, indent=2))


def main(argv: Sequence[str] = None) -> None:
    load_dotenv()
    p = argparse.ArgumentParser(prog="ttgov")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("-c", "--config", action="append")
        sp.add_argument("-s", "--set", action="append", metavar="KEY=VALUE")
        sp.add_argument("--out")

    sp = sub.add_parser("train")
    common(sp)
    sp.add_argument("--mode", choices=MODES, default="proposed")
    sp.add_argument("--seed", type=int, default=0)
    sp.set_defaults(fn=cmd_train)

    sp = sub.add_parser("experiment")
    common(sp)
    sp.add_argument("--modes", nargs="+", choices=MODES)
    sp.add_argument("--seeds", nargs="+", type=int)
    sp.add_argument("--workers", type=int, default=1)
    sp.set_defaults(fn=cmd_experiment)

    sp = sub.add_parser("report")
    sp.add_argument("root")
    sp.set_defaults(fn=cmd_report)

    sp = sub.add_parser("figures")
    common(sp)
    sp.add_argument("root")
    sp.set_defaults(fn=cmd_figures)

    sp = sub.add_parser("clip-sweep")
    common(sp)
    sp.add_argument("--clips", nargs="+", type=float, default=[0.30, 0.20, 0.10])
    sp.add_argument("--mode", choices=MODES, default="constrained")
    sp.add_argument("--seeds", nargs="+", type=int)
    sp.set_defaults(fn=cmd_clip_sweep)

    sp = sub.add_parser("check")
    common(sp)
    sp.add_argument("--constitution")
    sp.set_defaults(fn=cmd_check)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main(sys.argv[1:])
