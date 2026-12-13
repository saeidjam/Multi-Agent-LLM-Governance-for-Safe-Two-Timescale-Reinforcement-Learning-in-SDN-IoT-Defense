from __future__ import annotations

from typing import Dict, List, Optional, Protocol, Sequence

import numpy as np
import torch

from .env.sdn_env import SDNIoTEnv
from .env.traffic import Scenario
from .metrics import EpisodeStats
from .rl.ppo import IndependentPPO
from .types import Action


class Policy(Protocol):
    def act(self, obs: np.ndarray, masks: np.ndarray, env: SDNIoTEnv) -> List[int]:
        ...


class PPOPolicy:
    def __init__(self, learner: IndependentPPO, deterministic: bool = False):
        self.learner = learner
        self.deterministic = deterministic

    def act(self, obs: np.ndarray, masks: np.ndarray, env: SDNIoTEnv) -> List[int]:
        return self.learner.act(obs, masks, self.deterministic)


class StaticThresholdPolicy:
    def __init__(self, packetin_hi: float = 0.9, packetin_mid: float = 0.35, rate_hi: float = 0.95,
                 diversity_hi: float = 0.6, entropy_hi: float = 0.8):
        self.packetin_hi = packetin_hi
        self.packetin_mid = packetin_mid
        self.rate_hi = rate_hi
        self.diversity_hi = diversity_hi
        self.entropy_hi = entropy_hi

    def act(self, obs: np.ndarray, masks: np.ndarray, env: SDNIoTEnv) -> List[int]:
        out = []
        for o in obs:
            rate, queue, _, _, ent, div, pin, _ = o[:8]
            if pin >= self.packetin_hi or (rate >= self.rate_hi and queue > 0.5):
                out.append(int(Action.DROP_FLOW))
            elif pin >= self.packetin_mid or div >= self.diversity_hi:
                out.append(int(Action.RATE_LIMIT))
            elif ent >= self.entropy_hi and pin >= 0.5 * self.packetin_mid:
                out.append(int(Action.ALERT))
            else:
                out.append(int(Action.ALLOW))
        return out


def run_episode(env: SDNIoTEnv, policy: Policy, scenario: Optional[Scenario] = None, seed: Optional[int] = None,
                torch_seed: Optional[int] = None, horizon: Optional[int] = None) -> EpisodeStats:
    if torch_seed is not None:
        torch.manual_seed(torch_seed)
    obs = env.reset(scenario, seed)
    limit = horizon or env.cfg.horizon
    for _ in range(limit):
        masks = env.masks()
        acts = policy.act(obs, masks, env)
        res = env.step([Action(a) for a in acts])
        obs = res.obs
        if res.done or res.truncated:
            break
    return env.stats


def episode_record(stats: EpisodeStats, buffer: float, alpha: float = 0.9, **extra) -> Dict[str, float]:
    row = stats.summary(buffer, alpha)
    row["scenario"] = stats.scenario
    row.update(extra)
    return row
