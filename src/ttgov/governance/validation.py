from __future__ import annotations

import copy
from dataclasses import replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..config import Config
from ..env.sdn_env import SDNIoTEnv
from ..env.traffic import Scenario, campaign_scenarios
from ..policies import PPOPolicy, Policy, run_episode
from ..rl.ppo import IndependentPPO
from ..types import Action
from .constitution import Constitution

METRIC_KEYS = ("F1", "RTT_p95", "D_ctrl", "FlowMods", "DropRate")
AUX_KEYS = ("worst_F1", "disruption", "backlog_p95", "overload")


def _campaign_env(cfg: Config, pi: Constitution) -> SDNIoTEnv:
    env_cfg = replace(cfg.env, horizon=cfg.governance.campaign_horizon)
    env = SDNIoTEnv(env_cfg, cfg.traffic, pi, safety=True)
    env.record_trace = False
    return env


def _adapt(cfg: Config, learner: IndependentPPO, pi: Constitution, scenarios: Sequence[Scenario], rollouts: int,
           seed: int) -> IndependentPPO:
    if rollouts <= 0:
        return learner
    env = _campaign_env(cfg, pi)
    steps = rollouts * cfg.ppo.rollout
    rng = np.random.default_rng(seed)
    obs = env.reset(scenarios[0] if scenarios else None, seed)
    j = 0
    learner.clear()
    for _ in range(steps):
        masks = env.masks()
        acts = learner.act(obs, masks)
        res = env.step([Action(a) for a in acts])
        end = res.done or res.truncated
        learner.store(masks, res.rewards, end, res.obs, res.truncated)
        obs = res.obs
        if learner.ready:
            learner.update(obs)
        if end:
            j += 1
            sc = scenarios[j % len(scenarios)] if scenarios else None
            obs = env.reset(sc, int(rng.integers(2**31 - 1)))
    learner.clear()
    return learner


def evaluate_policy(cfg: Config, pi: Constitution, campaigns: Sequence[Mapping[str, Any]],
                    learner: Optional[IndependentPPO] = None, policy: Optional[Policy] = None,
                    seed: Optional[int] = None) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    gcfg = cfg.governance
    base_seed = gcfg.campaign_seed if seed is None else seed
    scenarios = campaign_scenarios(campaigns, base_seed, cfg.env.n_switches)
    if learner is not None:
        clone = learner.clone()
        clone = _adapt(cfg, clone, pi, scenarios, gcfg.adaptation_rollouts, base_seed + 17)
        clone.freeze_norm(True)
        policy = PPOPolicy(clone, deterministic=False)
    if policy is None:
        raise ValueError("evaluate_policy needs a learner or a policy")
    env = _campaign_env(cfg, pi)
    rows = []
    for j, sc in enumerate(scenarios):
        st = run_episode(env, policy, sc, seed=sc.seed, torch_seed=base_seed + j)
        s = st.summary(cfg.env.controller_buffer, gcfg.cvar_alpha)
        rows.append({
            "campaign": j,
            "type": sc.type,
            "F1": s["macro_f1"],
            "worst_F1": s["worst_f1"],
            "RTT_p95": s["rtt_p95"],
            "D_ctrl": s["d_ctrl"],
            "FlowMods": s["flowmods_per_step"],
            "DropRate": s["drop_rate"],
            "disruption": s["disruption"],
            "backlog_p95": s["backlog_p95"],
            "overload": s["overload"],
            "steps": s["steps"],
        })
    agg = {k: float(np.mean([r[k] for r in rows])) for k in METRIC_KEYS + AUX_KEYS}
    agg["worst_F1"] = float(np.min([r["worst_F1"] for r in rows]))
    return agg, rows


def metric_delta(m_cand: Mapping[str, float], m_k: Mapping[str, float]) -> Dict[str, float]:
    return {k: round(float(m_cand[k]) - float(m_k[k]), 6) for k in m_k if k in m_cand}


def non_regression(dm: Mapping[str, float], eps_f1: float, eps_rtt: float, eps_ctrl: float) -> Tuple[bool, List[str]]:
    reasons = []
    if dm["F1"] < -eps_f1:
        reasons.append(f"F1 regression {dm['F1']:+.4f} < -{eps_f1}")
    if dm["RTT_p95"] > eps_rtt:
        reasons.append(f"RTT_p95 regression {dm['RTT_p95']:+.3f} ms > {eps_rtt}")
    if dm["D_ctrl"] > eps_ctrl:
        reasons.append(f"controller load regression {dm['D_ctrl']:+.4f} > {eps_ctrl}")
    return (not reasons), reasons


def merge_campaigns(fixed: Sequence[Mapping[str, Any]], generated: Sequence[Mapping[str, Any]],
                    limit: int) -> List[Dict[str, Any]]:
    out = [dict(c, tag=c.get("tag", "fixed")) for c in fixed]
    seen = {tuple(sorted((k, str(v)) for k, v in c.items() if k != "rationale")) for c in out}
    for c in generated:
        key = tuple(sorted((k, str(v)) for k, v in c.items() if k != "rationale"))
        if key not in seen:
            out.append(dict(c))
            seen.add(key)
        if len(out) >= len(fixed) + limit:
            break
    return copy.deepcopy(out)
