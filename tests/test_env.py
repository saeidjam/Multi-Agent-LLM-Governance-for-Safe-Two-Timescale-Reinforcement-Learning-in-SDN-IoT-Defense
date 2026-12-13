import numpy as np

from ttgov.env.controller import ControllerMemory
from ttgov.env.sdn_env import SDNIoTEnv
from ttgov.env.traffic import Scenario, normalized_entropy
from ttgov.governance.constitution import Constitution
from ttgov.types import Action


def test_entropy_bounds():
    assert np.isclose(normalized_entropy(np.ones(16)), 1.0)
    assert np.isclose(normalized_entropy(np.eye(16)[0]), 0.0)
    assert normalized_entropy(np.zeros(16)) == 0.0


def test_controller_backlog_never_negative_and_bounded():
    c = ControllerMemory(4, 7.0, 0.0001, 64.0, 1.0, 1.0)
    c.reset(0)
    for _ in range(50):
        st = c.step(np.full(4, 5.0))
        assert 0.0 <= st.backlog <= 64.0 + 1e-6
    assert st.packetin_dropped > 0


def test_env_step_shapes_and_safety_mapping(small_cfg):
    env = SDNIoTEnv(small_cfg.env, small_cfg.traffic, Constitution(), safety=True)
    obs = env.reset(Scenario(type="saturation", intensity=1.1, switches="all", onset=0.0, duration=1.0, seed=3))
    assert obs.shape == (4, env.obs_dim)
    for _ in range(64):
        r = env.step([Action.QUARANTINE] * 4)
        assert r.rewards.shape == (4,)
        assert r.g.shape == (4, 4)
        if r.info["backlog"] >= env.pi.tau["backlog_hard"]:
            pass
        if r.done:
            break
    s = env.stats.summary(small_cfg.env.controller_buffer)
    assert 0.0 <= s["macro_f1"] <= 1.0
    assert s["mask_rate"] > 0.0
