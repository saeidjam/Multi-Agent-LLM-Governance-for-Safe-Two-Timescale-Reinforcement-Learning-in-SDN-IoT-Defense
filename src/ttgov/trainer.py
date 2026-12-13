from __future__ import annotations

import csv
import json
import time
from collections import deque
from dataclasses import replace
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import numpy as np
import torch

from .config import Config
from .env.sdn_env import SDNIoTEnv
from .env.traffic import Scenario
from .governance.audit import ArtifactLog, dumps
from .governance.constitution import Constitution
from .governance.llm_client import LLMClient
from .governance.reflect import GovernanceOutcome, Governor
from .policies import PPOPolicy, StaticThresholdPolicy, episode_record, run_episode
from .rl.ppo import IndependentPPO
from .types import N_ACTIONS, Action

MODES = ("static", "ppo_only", "constrained", "proposed")


def initial_constitution(cfg: Config, mode: str) -> Constitution:
    if mode in ("static", "ppo_only"):
        return Constitution.permissive()
    return Constitution.from_dict(cfg.constitution) if cfg.constitution else Constitution()


def build_env(cfg: Config, mode: str, pi: Constitution):
    safety = mode in ("constrained", "proposed")
    if cfg.env.backend == "live":
        from .env.live_env import LiveSDNEnv

        return LiveSDNEnv(cfg.env, cfg.traffic, pi, safety=safety)
    return SDNIoTEnv(cfg.env, cfg.traffic, pi, safety=safety)


def eval_scenarios(cfg: Config, seed: int) -> List[Scenario]:
    rng = np.random.default_rng(cfg.experiment.eval_seed_offset + 1000 * seed)
    probe = SDNIoTEnv(cfg.env, cfg.traffic, Constitution())
    return [probe.sample_scenario(rng) for _ in range(cfg.experiment.eval_episodes)]


class _CSV:
    def __init__(self, path: Path):
        self.path = path
        self.fh = None
        self.writer = None

    def write(self, row: Dict[str, Any]) -> None:
        if self.writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.fh = open(self.path, "w", newline="", encoding="utf-8")
            self.writer = csv.DictWriter(self.fh, fieldnames=list(row.keys()), extrasaction="ignore")
            self.writer.writeheader()
        self.writer.writerow(row)
        self.fh.flush()

    def close(self) -> None:
        if self.fh:
            self.fh.close()


class TwoTimescaleTrainer:
    def __init__(self, cfg: Config, mode: str, seed: int, out_dir: Path, client: Optional[LLMClient] = None,
                 verbose: bool = True):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.cfg = cfg
        self.mode = mode
        self.seed = seed
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.verbose = verbose
        torch.set_num_threads(max(1, cfg.experiment.device_threads))
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.pi = initial_constitution(cfg, mode)
        self.env = build_env(cfg, mode, self.pi)
        self.learner = None if mode == "static" else IndependentPPO(cfg.env.n_switches, self.env.obs_dim, N_ACTIONS,
                                                                       cfg.ppo, seed)
        if cfg.experiment.init_constitution:
            self.pi = Constitution.from_dict(json.loads(Path(cfg.experiment.init_constitution).read_text()))
            self.env.set_constitution(self.pi)
        if cfg.experiment.init_checkpoint and self.learner is not None:
            self.learner.load(Path(cfg.experiment.init_checkpoint))
        self.log = ArtifactLog(self.out / "governance") if mode == "proposed" else ArtifactLog(None)
        self.gov_enabled = mode == "proposed" and cfg.governance.enabled
        self.governor = Governor(cfg, self.log, client) if self.gov_enabled else None
        self.outcomes: List[GovernanceOutcome] = []
        self.global_step = 0
        (self.out / "config.json").write_text(dumps({"mode": mode, "seed": seed, "config": cfg.to_dict()}, indent=2))

    def _say(self, msg: str) -> None:
        if self.verbose:
            print(f"[{self.mode}|seed={self.seed}] {msg}", flush=True)

    def _govern(self, window: Deque[Dict[str, Any]]) -> None:
        g = self.cfg.governance
        if g.max_rounds and len(self.outcomes) >= g.max_rounds:
            return
        out = self.governor.reflect(self.pi, list(window), self.learner, self.global_step)
        self.outcomes.append(out)
        if out.accepted:
            self.pi = out.pi_next
            self.env.set_constitution(self.pi)
            self.learner.clear()
        self._say(f"governance round {out.round}: {out.status} pi={self.pi.digest()} "
                  f"dM={ {k: round(v, 4) for k, v in out.delta_metrics.items()} }")

    def train(self) -> List[Dict[str, Any]]:
        cfg = self.cfg
        if self.mode == "static":
            return []
        hist = _CSV(self.out / "train_episodes.csv")
        window: Deque[Dict[str, Any]] = deque(maxlen=cfg.governance.k_gov)
        t_start = time.time()
        rows = []
        for ep in range(cfg.experiment.train_episodes):
            scenario = self.env.sample_scenario(self.rng)
            obs = self.env.reset(scenario, int(self.rng.integers(2**31 - 1)))
            upd: Dict[str, float] = {}
            for _ in range(cfg.env.horizon):
                masks = self.env.masks()
                acts = self.learner.act(obs, masks)
                res = self.env.step([Action(a) for a in acts])
                end = res.done or res.truncated
                self.learner.store(masks, res.rewards, end, res.obs, res.truncated)
                obs = res.obs
                self.global_step += 1
                window.extend(self.env.pop_trace())
                if self.learner.ready:
                    upd = self.learner.update(obs)
                if (self.gov_enabled and ep >= cfg.governance.start_episode
                        and self.global_step % cfg.governance.k_gov == 0):
                    self._govern(window)
                if end:
                    break
            row = episode_record(self.env.stats, cfg.env.controller_buffer, cfg.governance.cvar_alpha,
                                 episode=ep, pi=self.pi.digest(), pi_version=self.pi.version,
                                 accepted=sum(o.accepted for o in self.outcomes), rounds=len(self.outcomes),
                                 kl=upd.get("kl", 0.0), entropy=upd.get("entropy", 0.0))
            hist.write(row)
            rows.append(row)
            if ep % cfg.experiment.log_every == 0:
                recent = rows[-cfg.experiment.log_every:]
                self._say(f"ep {ep} len={np.mean([r['steps'] for r in recent]):.0f} "
                          f"f1={np.mean([r['macro_f1'] for r in recent]):.3f} "
                          f"worst={np.mean([r['worst_f1'] for r in recent]):.3f} "
                          f"rtt95={np.mean([r['rtt_p95'] for r in recent]):.2f} "
                          f"disr={np.mean([r['disruption'] for r in recent]):.1f} "
                          f"{time.time() - t_start:.0f}s")
            if cfg.experiment.checkpoint_every and (ep + 1) % cfg.experiment.checkpoint_every == 0:
                self.save()
        hist.close()
        self.save()
        return rows

    def save(self) -> None:
        if self.learner is not None:
            self.learner.save(self.out / "checkpoints" / "agents.pt")
        (self.out / "constitution_final.json").write_text(self.pi.to_json(indent=2))

    def evaluate(self, scenarios: Optional[List[Scenario]] = None) -> List[Dict[str, Any]]:
        cfg = self.cfg
        scenarios = scenarios or eval_scenarios(cfg, self.seed)
        env = build_env(cfg, self.mode, self.pi)
        env.record_trace = cfg.experiment.save_traces
        if self.mode == "static":
            policy = StaticThresholdPolicy()
        else:
            clone = self.learner.clone()
            clone.freeze_norm(True)
            policy = PPOPolicy(clone, deterministic=cfg.experiment.eval_deterministic)
        out = _CSV(self.out / "eval_episodes.csv")
        rows = []
        for j, sc in enumerate(scenarios):
            st = run_episode(env, policy, sc, seed=sc.seed, torch_seed=cfg.experiment.eval_seed_offset + j)
            row = episode_record(st, cfg.env.controller_buffer, cfg.governance.cvar_alpha, episode=j, mode=self.mode,
                                 seed=self.seed, pi=self.pi.digest())
            out.write(row)
            rows.append(row)
            if cfg.experiment.save_traces:
                with open(self.out / "eval_traces.jsonl", "a", encoding="utf-8") as fh:
                    for r in env.pop_trace():
                        fh.write(json.dumps({"episode": j, **r}) + "\n")
        out.close()
        summary = {
            "mode": self.mode,
            "seed": self.seed,
            "pi": self.pi.digest(),
            "episodes": len(rows),
            "governance": self.governance_summary(),
        }
        for k in ("macro_f1", "worst_f1", "rtt_p95", "disruption", "flowmods_per_step", "d_ctrl", "drop_rate",
                  "backlog_p95", "cvar_loss", "steps"):
            v = np.array([r[k] for r in rows], float)
            summary[k] = float(v.mean())
            summary[f"{k}_sd"] = float(v.std(ddof=1)) if v.size > 1 else 0.0
        (self.out / "eval_summary.json").write_text(dumps(summary, indent=2))
        return rows

    def governance_summary(self) -> Dict[str, Any]:
        counts: Dict[str, int] = {}
        comps: Dict[str, int] = {}
        for o in self.outcomes:
            counts[o.status] = counts.get(o.status, 0) + 1
            if o.accepted:
                for k, v in o.components.items():
                    comps[k] = comps.get(k, 0) + v
        return {"rounds": len(self.outcomes), "status": counts, "accepted_components": comps}


def run(cfg: Config, mode: str, seed: int, root: Path, client: Optional[LLMClient] = None,
        verbose: bool = True) -> Dict[str, Any]:
    tr = TwoTimescaleTrainer(cfg, mode, seed, Path(root) / mode / f"seed_{seed}", client, verbose)
    tr.train()
    rows = tr.evaluate()
    return {"mode": mode, "seed": seed, "rows": rows, "governance": tr.governance_summary()}
