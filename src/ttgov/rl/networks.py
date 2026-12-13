from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


def _layer(i: int, o: int, gain: float = float(np.sqrt(2))) -> nn.Linear:
    lin = nn.Linear(i, o)
    nn.init.orthogonal_(lin.weight, gain)
    nn.init.zeros_(lin.bias)
    return lin


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128, layers: int = 2):
        super().__init__()

        def trunk() -> nn.Sequential:
            mods, d = [], obs_dim
            for _ in range(layers):
                mods += [_layer(d, hidden), nn.LayerNorm(hidden), nn.Tanh()]
                d = hidden
            return nn.Sequential(*mods)

        self.pi_body = trunk()
        self.v_body = trunk()
        self.pi_head = _layer(hidden, n_actions, 0.01)
        self.v_head = _layer(hidden, 1, 1.0)

    def logits(self, obs: torch.Tensor) -> torch.Tensor:
        return self.pi_head(self.pi_body(obs))

    def dist(self, obs: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Categorical:
        return Categorical(logits=apply_mask(self.logits(obs), mask))

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.v_head(self.v_body(obs)).squeeze(-1)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.logits(obs), self.value(obs)


def apply_mask(logits: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    if mask is None:
        return logits
    return logits.masked_fill(mask <= 0, torch.finfo(logits.dtype).min / 2)


class RunningNorm:
    def __init__(self, dim: int, clip: float = 8.0, eps: float = 1e-4):
        self.mean = np.zeros(dim, dtype=np.float64)
        self.var = np.ones(dim, dtype=np.float64)
        self.count = eps
        self.clip = clip
        self.frozen = False

    def update(self, x: np.ndarray) -> None:
        if self.frozen:
            return
        x = np.asarray(x, dtype=np.float64).reshape(-1, self.mean.size)
        bm, bv, bc = x.mean(0), x.var(0), x.shape[0]
        delta = bm - self.mean
        tot = self.count + bc
        self.mean = self.mean + delta * bc / tot
        m2 = self.var * self.count + bv * bc + delta**2 * self.count * bc / tot
        self.var = m2 / tot
        self.count = tot

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -self.clip, self.clip).astype(np.float32)

    def state_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "var": self.var.tolist(), "count": self.count}

    def load_state_dict(self, d: dict) -> None:
        self.mean = np.asarray(d["mean"])
        self.var = np.asarray(d["var"])
        self.count = float(d["count"])
