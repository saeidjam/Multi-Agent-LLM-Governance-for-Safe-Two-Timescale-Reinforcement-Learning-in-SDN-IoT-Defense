import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ttgov.config import LLMConfig, load_config
from ttgov.governance.audit import ArtifactLog
from ttgov.governance.llm_client import CallMeta, LLMClient, LLMParseError


class ScriptedClient(LLMClient):
    def __init__(self, script: Dict[str, Any], log: ArtifactLog = None):
        super().__init__(LLMConfig(provider="none"), log)
        self.script = script
        self.calls: List[Tuple[str, str]] = []

    def available(self) -> bool:
        return True

    def complete_json(self, role: str, system: str, user: str):
        self.calls.append((role, user))
        out = self.script.get(role)
        if callable(out):
            out = out(user)
        if isinstance(out, Exception):
            raise out
        if out is None:
            raise LLMParseError(f"no script for {role}")
        return out, CallMeta(role, "x", "y", 0.0, True, "scripted", "scripted", {})


@pytest.fixture
def small_cfg():
    return load_config(overrides=[
        "env.horizon=128",
        "governance.k_gov=64",
        "governance.campaign_horizon=64",
        "ppo.rollout=32",
        "experiment.train_episodes=2",
        "experiment.eval_episodes=2",
        "governance.start_episode=0",
    ])
