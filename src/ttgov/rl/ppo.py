from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.distributions import Categorical

from ..config import PPOConfig
from .networks import ActorCritic, RunningNorm, apply_mask


@dataclass
class Rollout:
    obs: np.ndarray
    mask: np.ndarray
    act: np.ndarray
    logp: np.ndarray
    val: np.ndarray
    rew: np.ndarray
    end: np.ndarray
    boot: np.ndarray
    ptr: int = 0

    @classmethod
    def empty(cls, size: int, obs_dim: int, n_actions: int) -> "Rollout":
        return cls(
            obs=np.zeros((size, obs_dim), np.float32),
            mask=np.ones((size, n_actions), np.float32),
            act=np.zeros(size, np.int64),
            logp=np.zeros(size, np.float32),
            val=np.zeros(size, np.float32),
            rew=np.zeros(size, np.float32),
            end=np.zeros(size, np.float32),
            boot=np.zeros(size, np.float32),
        )

    @property
    def full(self) -> bool:
        return self.ptr >= self.obs.shape[0]


class PPOAgent:
    def __init__(self, obs_dim: int, n_actions: int, cfg: PPOConfig, seed: int = 0):
        self.cfg = cfg
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.device = torch.device(cfg.device)
        torch.manual_seed(seed)
        self.net = ActorCritic(obs_dim, n_actions, cfg.hidden, cfg.layers).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr, eps=1e-5)
        self.norm = RunningNorm(obs_dim)
        self.buf = Rollout.empty(cfg.rollout, obs_dim, n_actions)
        self.rng = np.random.default_rng(seed)
        self.updates = 0
        self.last_stats: Dict[str, float] = {}

    def _t(self, x: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(x, device=self.device)

    @torch.no_grad()
    def act(self, obs: np.ndarray, mask: np.ndarray, deterministic: bool = False) -> Tuple[int, float, float, np.ndarray]:
        if self.cfg.obs_norm:
            self.norm.update(obs[None])
            o = self.norm(obs)
        else:
            o = obs.astype(np.float32)
        m = self._t(mask[None]) if self.cfg.mask_logits else None
        logits, v = self.net(self._t(o[None]))
        dist = Categorical(logits=apply_mask(logits, m))
        a = int(torch.argmax(dist.probs, -1).item()) if deterministic else int(dist.sample().item())
        return a, float(dist.log_prob(torch.tensor([a], device=self.device)).item()), float(v.item()), o

    @torch.no_grad()
    def value(self, obs: np.ndarray) -> float:
        o = self.norm(obs) if self.cfg.obs_norm else obs.astype(np.float32)
        return float(self.net.value(self._t(o[None])).item())

    def store(self, o: np.ndarray, mask: np.ndarray, a: int, logp: float, v: float, r: float, end: bool,
              boot: float) -> None:
        b, p = self.buf, self.buf.ptr
        b.obs[p], b.mask[p], b.act[p], b.logp[p], b.val[p], b.rew[p] = o, mask, a, logp, v, r
        b.end[p], b.boot[p] = float(end), boot
        b.ptr += 1

    def clear(self) -> None:
        self.buf.ptr = 0

    def _gae(self, last_value: float) -> Tuple[np.ndarray, np.ndarray]:
        b, c = self.buf, self.cfg
        n = b.ptr
        adv = np.zeros(n, np.float32)
        nxt_adv = 0.0
        for t in reversed(range(n)):
            if b.end[t]:
                nv, nxt_adv = b.boot[t], 0.0
            else:
                nv = b.val[t + 1] if t + 1 < n else last_value
            delta = b.rew[t] + c.gamma * nv - b.val[t]
            nxt_adv = delta + c.gamma * c.gae_lambda * nxt_adv
            adv[t] = nxt_adv
        return adv, adv + b.val[:n]

    def update(self, last_value: float) -> Dict[str, float]:
        b, c = self.buf, self.cfg
        n = b.ptr
        if n == 0:
            return {}
        adv, ret = self._gae(last_value)
        obs, mask, act = self._t(b.obs[:n]), self._t(b.mask[:n]), self._t(b.act[:n])
        old_logp, old_v = self._t(b.logp[:n]), self._t(b.val[:n])
        adv_t, ret_t = self._t(adv), self._t(ret)
        stats = {"pi_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "kl": 0.0, "clipfrac": 0.0}
        k = 0
        stop = False
        for _ in range(c.epochs):
            idx = self.rng.permutation(n)
            for s in range(0, n, c.minibatch):
                j = self._t(idx[s:s + c.minibatch])
                dist = self.net.dist(obs[j], mask[j] if c.mask_logits else None)
                logp = dist.log_prob(act[j])
                ratio = torch.exp(logp - old_logp[j])
                a = adv_t[j]
                a = (a - a.mean()) / (a.std() + 1e-8) if a.numel() > 1 else a
                pg = -torch.min(ratio * a, torch.clamp(ratio, 1 - c.clip, 1 + c.clip) * a).mean()
                v = self.net.value(obs[j])
                v_clip = old_v[j] + torch.clamp(v - old_v[j], -c.value_clip, c.value_clip)
                vl = 0.5 * torch.max((v - ret_t[j]) ** 2, (v_clip - ret_t[j]) ** 2).mean()
                ent = dist.entropy().mean()
                loss = pg + c.value_coef * vl - c.entropy_coef * ent
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), c.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    kl = ((ratio - 1) - torch.log(ratio)).mean().item()
                    cf = ((ratio - 1).abs() > c.clip).float().mean().item()
                stats["pi_loss"] += pg.item()
                stats["v_loss"] += vl.item()
                stats["entropy"] += ent.item()
                stats["kl"] += kl
                stats["clipfrac"] += cf
                k += 1
                if c.target_kl and kl > 1.5 * c.target_kl:
                    stop = True
                    break
            if stop:
                break
        self.clear()
        self.updates += 1
        self.last_stats = {key: val / max(1, k) for key, val in stats.items()}
        return self.last_stats

    def state_dict(self) -> Dict:
        return {"net": self.net.state_dict(), "opt": self.opt.state_dict(), "norm": self.norm.state_dict(),
                "updates": self.updates}

    def load_state_dict(self, d: Dict) -> None:
        self.net.load_state_dict(d["net"])
        if "opt" in d:
            self.opt.load_state_dict(d["opt"])
        self.norm.load_state_dict(d["norm"])
        self.updates = int(d.get("updates", 0))


class IndependentPPO:
    def __init__(self, n_agents: int, obs_dim: int, n_actions: int, cfg: PPOConfig, seed: int = 0):
        self.cfg = cfg
        self.agents: List[PPOAgent] = [PPOAgent(obs_dim, n_actions, cfg, seed * 1000 + i) for i in range(n_agents)]
        self._cache: List[Tuple[int, float, float, np.ndarray]] = []
        self._stacked = None

    def __len__(self) -> int:
        return len(self.agents)

    def __deepcopy__(self, memo):
        cls = self.__class__
        new = cls.__new__(cls)
        memo[id(self)] = new
        for k, v in self.__dict__.items():
            setattr(new, k, None if k == "_stacked" else copy.deepcopy(v, memo))
        return new

    def _params(self) -> Dict[str, torch.Tensor]:
        if self._stacked is None:
            sds = [ag.net.state_dict() for ag in self.agents]
            self._stacked = {k: torch.stack([sd[k].detach() for sd in sds]) for k in sds[0]}
        return self._stacked

    def _trunk(self, p: Dict[str, torch.Tensor], x: torch.Tensor, prefix: str) -> torch.Tensor:
        for l in range(self.cfg.layers):
            w, b = p[f"{prefix}.{3 * l}.weight"], p[f"{prefix}.{3 * l}.bias"]
            x = torch.baddbmm(b.unsqueeze(1), x, w.transpose(1, 2))
            mu = x.mean(-1, keepdim=True)
            var = x.var(-1, unbiased=False, keepdim=True)
            x = (x - mu) * torch.rsqrt(var + 1e-5)
            x = torch.tanh(x * p[f"{prefix}.{3 * l + 1}.weight"].unsqueeze(1) + p[f"{prefix}.{3 * l + 1}.bias"].unsqueeze(1))
        return x

    def _batched(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        p = self._params()
        h = self._trunk(p, x, "pi_body")
        logits = torch.baddbmm(p["pi_head.bias"].unsqueeze(1), h, p["pi_head.weight"].transpose(1, 2))
        hv = self._trunk(p, x, "v_body")
        v = torch.baddbmm(p["v_head.bias"].unsqueeze(1), hv, p["v_head.weight"].transpose(1, 2)).squeeze(-1)
        return logits, v

    @torch.no_grad()
    def act(self, obs: np.ndarray, masks: np.ndarray, deterministic: bool = False) -> List[int]:
        normed = []
        for i, ag in enumerate(self.agents):
            if self.cfg.obs_norm:
                ag.norm.update(obs[i][None])
                normed.append(ag.norm(obs[i]))
            else:
                normed.append(obs[i].astype(np.float32))
        o = np.stack(normed)
        dev = self.agents[0].device
        logits, v = self._batched(torch.as_tensor(o[:, None, :], device=dev))
        logits, v = logits[:, 0], v[:, 0]
        m = torch.as_tensor(masks, device=dev) if self.cfg.mask_logits else None
        dist = Categorical(logits=apply_mask(logits, m))
        a = torch.argmax(dist.probs, -1) if deterministic else dist.sample()
        logp = dist.log_prob(a)
        a_l, lp_l, v_l = a.tolist(), logp.tolist(), v.tolist()
        self._cache = [(int(a_l[i]), float(lp_l[i]), float(v_l[i]), o[i]) for i in range(len(self.agents))]
        return [c[0] for c in self._cache]

    def store(self, masks: np.ndarray, rewards: np.ndarray, end: bool, next_obs: Optional[np.ndarray],
              truncated: bool) -> None:
        for i, ag in enumerate(self.agents):
            a, logp, v, o = self._cache[i]
            boot = ag.value(next_obs[i]) if (end and truncated and next_obs is not None) else 0.0
            ag.store(o, masks[i], a, logp, v, float(rewards[i]), end, boot)

    @property
    def ready(self) -> bool:
        return all(ag.buf.full for ag in self.agents)

    def update(self, next_obs: np.ndarray) -> Dict[str, float]:
        self._stacked = None
        out: Dict[str, float] = {}
        for i, ag in enumerate(self.agents):
            st = ag.update(ag.value(next_obs[i]))
            for k, v in st.items():
                out[k] = out.get(k, 0.0) + v / len(self.agents)
        return out

    def clear(self) -> None:
        for ag in self.agents:
            ag.clear()

    def freeze_norm(self, frozen: bool = True) -> None:
        for ag in self.agents:
            ag.norm.frozen = frozen

    def clone(self) -> "IndependentPPO":
        return copy.deepcopy(self)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"agents": [ag.state_dict() for ag in self.agents]}, path)

    def load(self, path: Path) -> None:
        d = torch.load(Path(path), map_location=self.cfg.device, weights_only=False)
        for ag, sd in zip(self.agents, d["agents"]):
            ag.load_state_dict(sd)
        self._stacked = None
