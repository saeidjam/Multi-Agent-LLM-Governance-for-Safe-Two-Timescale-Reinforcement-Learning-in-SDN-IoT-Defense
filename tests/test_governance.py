from conftest import ScriptedClient

from ttgov.env.sdn_env import SDNIoTEnv
from ttgov.env.traffic import Scenario
from ttgov.governance.audit import ArtifactLog
from ttgov.governance.constitution import Constitution
from ttgov.governance.llm_client import LLMClient, LLMUnavailable, extract_json
from ttgov.governance.reflect import Governor
from ttgov.policies import PPOPolicy, run_episode
from ttgov.rl.ppo import IndependentPPO
from ttgov.types import N_ACTIONS

CRITIC = {
    "findings": [{"mode": "controller_saturation", "severity": "high", "evidence": ["backlog_p95"], "switches": [0]}],
    "proposals": [{"component": "weight", "intent": "reweight", "target": "ctrl", "suggestion": "raise", "expected_effect": "less load"}],
    "no_change": False,
}
COMPILER = {"rationale": "raise controller penalty", "edits": [{"op": "weight_scale", "key": "ctrl", "factor": 1.2}]}
REDTEAM = {"campaigns": [{"type": "saturation", "intensity": 5.0, "switches": [0, 9], "period": 3}]}


def _trace(cfg, learner):
    env = SDNIoTEnv(cfg.env, cfg.traffic, Constitution(), safety=True)
    run_episode(env, PPOPolicy(learner), Scenario(type="correlated", intensity=1.0, switches="all", onset=0.0, seed=5))
    return env.pop_trace()


def _setup(cfg, tmp_path, script):
    learner = IndependentPPO(cfg.env.n_switches, 28, N_ACTIONS, cfg.ppo, 0)
    log = ArtifactLog(tmp_path)
    gov = Governor(cfg, log, ScriptedClient(script, log))
    return learner, gov, log


def test_accept_path_requires_judge_safe_and_nonregression(small_cfg, tmp_path):
    small_cfg.governance.eps_f1 = 1.0
    small_cfg.governance.eps_rtt = 100.0
    small_cfg.governance.eps_ctrl = 1.0
    script = {"critic": CRITIC, "compiler": COMPILER, "redteam": REDTEAM,
              "judge": {"approve": True, "reason": "ok", "risks": []}}
    learner, gov, log = _setup(small_cfg, tmp_path, script)
    pi = Constitution()
    out = gov.reflect(pi, _trace(small_cfg, learner), learner, 64)
    assert out.status == "accepted", out.reasons
    assert out.pi_next.w["ctrl"] > pi.w["ctrl"]
    assert out.pi_next.version == pi.version + 1
    rounds = log.read("governance_rounds.jsonl")
    assert rounds and rounds[-1]["status"] == "accepted"
    assert all(c["intensity"] <= 1.2 for c in rounds[-1]["campaigns"])


def test_judge_cannot_override_failed_checks(small_cfg, tmp_path):
    small_cfg.governance.eps_f1 = -1.0
    script = {"critic": CRITIC, "compiler": COMPILER, "redteam": REDTEAM,
              "judge": {"approve": True, "reason": "ok", "risks": []}}
    learner, gov, _ = _setup(small_cfg, tmp_path, script)
    pi = Constitution()
    out = gov.reflect(pi, _trace(small_cfg, learner), learner, 64)
    assert out.status == "rejected"
    assert out.pi_next.digest() == pi.digest()


def test_fail_closed_on_invalid_and_unavailable(small_cfg, tmp_path):
    learner, gov, _ = _setup(small_cfg, tmp_path, {"critic": CRITIC, "compiler": {"rationale": "x", "edits": [{"op": "set_theta", "value": 1}]}})
    pi = Constitution()
    tr = _trace(small_cfg, learner)
    assert gov.reflect(pi, tr, learner, 64).status == "invalid"
    learner, gov, _ = _setup(small_cfg, tmp_path, {"critic": LLMUnavailable("down")})
    out = gov.reflect(pi, tr, learner, 64)
    assert out.status == "unavailable" and out.pi_next.digest() == pi.digest()
    learner, gov, _ = _setup(small_cfg, tmp_path, {"critic": CRITIC, "compiler": {"edits": [{"op": "mask_remove", "id": "base.overload_heavy"}]}})
    assert gov.reflect(pi, tr, learner, 64).status == "merge_failed"


def test_missing_api_key_is_unavailable(small_cfg, monkeypatch):
    monkeypatch.delenv(small_cfg.governance.llm.api_key_env, raising=False)
    client = LLMClient(small_cfg.governance.llm)
    assert not client.available()


def test_extract_json_handles_fenced_output():
    assert extract_json('text ```json\n{"a": {"b": 1}}\n``` tail') == {"a": {"b": 1}}
    assert extract_json('prefix {"x": "}"} suffix') == {"x": "}"}
