import pytest

from ttgov.governance.constitution import (Constitution, MergeError, deduplicate, hard_safety, merge, normalize,
                                           schema_check)
from ttgov.types import ALWAYS_ADMISSIBLE, FAMILIES, Action


def test_default_constitution_is_safe():
    rep = hard_safety(Constitution(), 7.0, 1.0, 64.0)
    assert rep.safe, rep.violations
    assert rep.probes > 0


def test_always_admissible_actions_survive_every_context():
    pi = Constitution()
    ctx = {"backlog": 63.0, "ctrl_util": 1.0, "flow_pressure": 1.2, "actuation": 1.0, "packetin": 30.0}
    allowed = pi.admissible(ctx)
    assert ALWAYS_ADMISSIBLE <= allowed
    assert not (allowed & FAMILIES["heavy"])


def test_threshold_edit_is_range_and_step_clipped():
    pi = Constitution()
    delta = normalize({"edits": [{"op": "threshold_set", "key": "backlog_soft", "value": 1000}]})
    ok, errs = schema_check(delta, 8)
    assert ok, errs
    cand, rep = merge(pi, delta, max_threshold_step=0.1)
    assert cand.tau["backlog_soft"] <= 32.0 + 0.1 * 48.0 + 1e-6
    assert "tau.backlog_soft" in rep.clipped


def test_locked_mask_cannot_be_removed():
    pi = Constitution()
    delta = normalize({"edits": [{"op": "mask_remove", "id": "base.overload_heavy"}]})
    with pytest.raises(MergeError):
        merge(pi, delta)


def test_conflicting_edits_fail_merge():
    pi = Constitution()
    delta = normalize({"edits": [
        {"op": "weight_set", "key": "ctrl", "value": 0.9},
        {"op": "weight_scale", "key": "ctrl", "factor": 1.2},
    ]})
    with pytest.raises(MergeError):
        merge(pi, delta)


def test_schema_rejects_unknown_ops_and_keys():
    ok, errs = schema_check({"edits": [{"op": "rewrite_weights"}, {"op": "threshold_set", "key": "nope", "value": 1}]}, 8)
    assert not ok and len(errs) >= 2


def test_mask_add_reshapes_feasible_set_and_dedup_drops_noops():
    pi = Constitution()
    delta = deduplicate(normalize({"edits": [
        {"op": "mask_add", "id": "mimicry_guard", "family": "heavy", "actions": ["QUARANTINE"],
         "when": [{"key": "entropy", "cmp": "<", "value": 0.3}, {"key": "queue", "cmp": "<", "value": 0.4}]},
        {"op": "weight_scale", "key": "sec", "factor": 1.0},
    ]}), pi)
    assert len(delta["edits"]) == 1
    cand, _ = merge(pi, delta)
    ctx = {"entropy": 0.1, "queue": 0.1, "backlog": 0.0}
    assert Action.QUARANTINE not in cand.admissible(ctx)
    assert Action.QUARANTINE in pi.admissible(ctx)
    assert hard_safety(cand, 7.0, 1.0, 64.0).safe


def test_hard_safety_catches_capacity_violation():
    pi = Constitution()
    pi.chi["flowmod_budget"] = 16.0
    pi.chi["meter_budget"] = 8.0
    rep = hard_safety(pi, 7.0, 1.0, 64.0)
    assert not rep.safe


def test_roundtrip_digest_stable():
    pi = Constitution()
    assert Constitution.from_dict(pi.to_dict()).digest() == pi.digest()
