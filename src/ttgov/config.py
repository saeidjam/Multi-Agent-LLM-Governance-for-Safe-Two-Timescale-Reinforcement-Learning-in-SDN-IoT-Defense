from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml


@dataclass
class EnvConfig:
    backend: str = "sim"
    n_switches: int = 4
    hosts_per_switch: int = 10
    horizon: int = 1024
    dt: float = 1.0
    controller_service_rate: float = 7.0
    controller_service_cv: float = 0.25
    controller_buffer: float = 64.0
    packetin_per_job: float = 40.0
    rule_apply_delay_mean: float = 1.5
    flow_table_capacity: int = 1500
    flow_idle_timeout: float = 12.0
    rule_ttl: int = 24
    queue_capacity: float = 1.0
    switch_service: float = 1.0
    mirror_overhead: float = 0.12
    traffic_bins: int = 16
    delay_queue_scale: float = 0.08
    rtt_base_ms: float = 76.0
    rtt_queue_ms: float = 3.0
    rtt_miss_ms: float = 6.0
    rtt_noise_ms: float = 0.35
    overload_backlog_frac: float = 0.95
    overload_patience: int = 24
    queue_overflow_patience: int = 32
    actuation_ema: float = 0.2
    slow_ema: float = 0.05
    live_endpoint: str = "http://127.0.0.1:8080/ttgov"
    live_step_seconds: float = 1.0
    live_rtt_scale: float = 10.0


@dataclass
class TrafficConfig:
    benign_rate: float = 0.32
    benign_rate_jitter: float = 0.06
    sensing_period: int = 8
    background_flows: float = 3.0
    sync_burst_prob: float = 0.015
    sync_burst_len: int = 18
    sync_burst_gain: float = 0.45
    sync_burst_flows: float = 9.0
    discovery_prob: float = 0.012
    discovery_len: int = 6
    discovery_flows: float = 45.0
    attack_prob: float = 0.85
    intensity_range: Sequence[float] = (0.25, 1.15)
    sync_prob_range: Sequence[float] = (0.2, 0.9)
    onset_range: Sequence[float] = (0.05, 0.45)
    duration_range: Sequence[float] = (0.3, 0.8)
    burst_period_range: Sequence[int] = (12, 40)
    scenario_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "saturation": 1.0,
            "low_and_slow": 1.0,
            "burst_idle": 1.0,
            "mimicry": 1.0,
            "correlated": 1.0,
        }
    )


@dataclass
class PPOConfig:
    clip: float = 0.2
    gamma: float = 0.99
    gae_lambda: float = 0.95
    lr: float = 3e-4
    epochs: int = 4
    minibatch: int = 32
    rollout: int = 64
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    value_clip: float = 0.2
    max_grad_norm: float = 0.5
    target_kl: float = 0.03
    hidden: int = 128
    layers: int = 2
    mask_logits: bool = False
    obs_norm: bool = True
    device: str = "cpu"


@dataclass
class LLMConfig:
    provider: str = "openai"
    model: str = "gpt-4o-mini"
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "TTGOV_LLM_API_KEY"
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 1800
    seed: int = 7
    timeout_s: float = 60.0
    retries: int = 2
    json_mode: bool = True
    replay_path: Optional[str] = None


@dataclass
class GovernanceConfig:
    enabled: bool = True
    k_gov: int = 512
    eps_f1: float = 0.01
    eps_rtt: float = 1.0
    eps_ctrl: float = 0.02
    cvar_alpha: float = 0.9
    campaign_horizon: int = 256
    campaign_max: int = 4
    fixed_campaigns: List[Dict[str, Any]] = field(
        default_factory=lambda: [
            {"type": "burst_idle", "intensity": 0.9, "sync_prob": 0.6, "switches": "all"},
            {"type": "mimicry", "intensity": 0.7, "sync_prob": 0.8, "switches": "all"},
            {"type": "correlated", "intensity": 1.0, "sync_prob": 0.9, "switches": "all"},
        ]
    )
    campaign_seed: int = 1337
    adaptation_rollouts: int = 2
    start_episode: int = 50
    max_rounds: int = 0
    memory_window: int = 6
    max_edits: int = 8
    max_threshold_step: float = 0.35
    max_weight_step: float = 0.5
    llm: LLMConfig = field(default_factory=LLMConfig)


@dataclass
class ExperimentConfig:
    name: str = "proposed"
    mode: str = "proposed"
    seeds: Sequence[int] = (0, 1, 2, 3, 4)
    train_episodes: int = 800
    eval_episodes: int = 40
    eval_seed_offset: int = 100000
    out_dir: str = "runs"
    log_every: int = 10
    checkpoint_every: int = 100
    save_traces: bool = False
    eval_deterministic: bool = True
    init_checkpoint: Optional[str] = None
    init_constitution: Optional[str] = None
    device_threads: int = 1


@dataclass
class Config:
    env: EnvConfig = field(default_factory=EnvConfig)
    traffic: TrafficConfig = field(default_factory=TrafficConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    governance: GovernanceConfig = field(default_factory=GovernanceConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    constitution: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def _merge(dc: Any, data: Dict[str, Any]) -> Any:
    if not dataclasses.is_dataclass(dc):
        return data
    kwargs = {}
    for f in dataclasses.fields(dc):
        cur = getattr(dc, f.name)
        if f.name in data:
            val = data[f.name]
            if dataclasses.is_dataclass(cur) and isinstance(val, dict):
                kwargs[f.name] = _merge(cur, val)
            elif isinstance(cur, dict) and isinstance(val, dict) and f.name != "constitution":
                merged = copy.deepcopy(cur)
                merged.update(val)
                kwargs[f.name] = merged
            else:
                kwargs[f.name] = copy.deepcopy(val)
        else:
            kwargs[f.name] = copy.deepcopy(cur)
    return type(dc)(**kwargs)


def _coerce(raw: str) -> Any:
    try:
        return yaml.safe_load(raw)
    except yaml.YAMLError:
        return raw


def apply_overrides(data: Dict[str, Any], overrides: Sequence[str]) -> Dict[str, Any]:
    out = copy.deepcopy(data)
    for item in overrides or ():
        if "=" not in item:
            raise ValueError(f"override must be key=value: {item}")
        key, raw = item.split("=", 1)
        node = out
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _coerce(raw)
    return out


def load_config(paths: Sequence[str] = (), overrides: Sequence[str] = ()) -> Config:
    data: Dict[str, Any] = {}
    for p in paths:
        with open(Path(p), "r", encoding="utf-8") as fh:
            layer = yaml.safe_load(fh) or {}
        data = _deep_update(data, layer)
    data = apply_overrides(data, overrides)
    cfg = _merge(Config(), data)
    if cfg.governance.k_gov % cfg.ppo.rollout != 0:
        raise ValueError("governance.k_gov must be a multiple of ppo.rollout")
    return cfg


def _deep_update(base: Dict[str, Any], layer: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in layer.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out
