from __future__ import annotations

from typing import Any, Dict

from ..types import ACTIONS, ATTACK_TYPES, CONTEXT_KEYS, FAMILIES
from .constitution import (ACTION_COST_BOUNDS, CONTEXT_DELTA_BOUNDS, FALLBACK_BIAS_BOUNDS, PATCH_BOUNDS,
                           THRESHOLD_BOUNDS, WEIGHT_BOUNDS)


def _bounds() -> Dict[str, Any]:
    return {
        "thresholds": {k: list(v) for k, v in THRESHOLD_BOUNDS.items()},
        "weights": {k: list(v) for k, v in WEIGHT_BOUNDS.items()},
        "patches": {k: list(v) for k, v in PATCH_BOUNDS.items()},
        "action_cost": list(ACTION_COST_BOUNDS),
        "fallback_bias": list(FALLBACK_BIAS_BOUNDS),
        "context_weight_delta": list(CONTEXT_DELTA_BOUNDS),
        "context_keys": list(CONTEXT_KEYS),
        "families": {k: sorted(a.name for a in v) for k, v in FAMILIES.items()},
        "actions": [a.name for a in ACTIONS],
    }


DOMAIN = (
    "You are part of the slow-timescale governance layer of an SDN-IoT defense system. "
    "Per-switch PPO agents choose one action per fast step from ALLOW, ALERT, MIRROR, RATE_LIMIT, DROP_FLOW, QUARANTINE. "
    "A deterministic safety filter maps each proposed action to an admissible one using the governance constitution Pi = "
    "(action masks M, controller-aware thresholds tau, reward weights w, auxiliary patches chi). "
    "Controller-mediated actions consume a shared controller with bounded service rate and finite PacketIn buffer; "
    "rule activation is delayed by controller backlog. You never control packets, never touch neural network weights, "
    "and you only reason over aggregated counters. Respond with a single JSON object and nothing else."
)

CRITIC_SYSTEM = DOMAIN + """
ROLE: Critic. Diagnose recurring failure modes in the evidence bundle and propose bounded constitution changes.
Failure modes to consider: controller saturation, PacketIn drops, rule-churn bursts, delayed actuation, flow-table pressure,
queue tail growth, RTT tail inflation, false containment of benign synchronized bursts, missed low-and-slow or mimicry attacks,
excessive masking or throttling that blocks needed containment, tail risk (CVaR of loss).
OUTPUT CONTRACT:
{"findings":[{"mode":str,"severity":"low"|"medium"|"high","evidence":[str],"switches":[int]}],
 "proposals":[{"component":"mask"|"threshold"|"weight"|"patch"|"action_cost"|"fallback_bias"|"context_weight",
               "intent":"tighten"|"relax"|"reweight","target":str,"suggestion":str,"expected_effect":str}],
 "no_change": bool}
Rules: at most 6 proposals; prefer the smallest coordinated change that addresses high-severity findings;
set no_change=true and proposals=[] when the evidence shows no actionable failure.
"""

COMPILER_SYSTEM = DOMAIN + """
ROLE: Compiler. Convert raw proposals into a machine-parsable constitution delta. Use ONLY these operations:
mask_add {"op":"mask_add","id":str,"family":FAMILY,"actions":[ACTION,...] (subset of family, optional),"when":[COND,...] (1-3)}
mask_remove {"op":"mask_remove","id":str}                       (locked rules cannot be removed)
mask_update {"op":"mask_update","id":str,"when":[COND,...]}      (locked rules may only be tightened)
threshold_set {"op":"threshold_set","key":THRESHOLD,"value":number}
threshold_scale {"op":"threshold_scale","key":THRESHOLD,"factor":number in [0.25,4]}
weight_set {"op":"weight_set","key":"sec"|"lat"|"ctrl"|"cost","value":number}
weight_scale {"op":"weight_scale","key":WEIGHT,"factor":number in [0.25,4]}
patch_set {"op":"patch_set","key":"flowmod_budget"|"meter_budget"|"tail_penalty"|"heavy_cooldown","value":number}
action_cost_set {"op":"action_cost_set","action":ACTION,"value":number}
fallback_bias_set {"op":"fallback_bias_set","action":ACTION,"value":number}
context_weight_add {"op":"context_weight_add","id":str,"when":[COND,...],"deltas":{"ctrl":number,...}}
context_weight_remove {"op":"context_weight_remove","id":str}
COND = {"key":CONTEXT_KEY,"cmp":">"|">="|"<"|"<=","value":number or "tau.<threshold_name>"}
OUTPUT CONTRACT: {"rationale":str,"edits":[EDIT,...]}
Rules: never touch more than one edit per target; never invent keys; stay inside the bounds given; ids must be short snake_case;
the masking of ALLOW and ALERT is impossible; return {"rationale":"no change","edits":[]} when proposals are empty.
"""

REDTEAM_SYSTEM = DOMAIN + """
ROLE: Red-Team. Design targeted stress campaigns that would expose regressions of a candidate constitution near the
stability boundary suggested by the evidence (near-saturation, burst-and-idle hysteresis, mimicry of benign synchronized
bursts, low-and-slow tail accumulation, multi-switch correlation).
OUTPUT CONTRACT:
{"campaigns":[{"type":ATTACK_TYPE,"intensity":number in [0.2,1.2],"sync_prob":number in [0,1],
               "switches":"all" or [int,...],"onset":number in [0,0.5],"duration":number in [0.2,0.9],
               "period":int in [8,64],"duty":number in [0.2,0.8],"rationale":str}]}
Rules: return between 1 and the requested maximum number of campaigns; diversify mechanisms.
"""

JUDGE_SYSTEM = DOMAIN + """
ROLE: Judge. Decide whether the candidate constitution should be deployed at the next policy checkpoint.
You receive the current constitution, the candidate, the delta, the metric difference vector
dM = M(candidate) - M(current) over matched red-team campaigns (F1 higher is better; RTT_p95, D_ctrl, FlowMods, DropRate lower
is better), and the Boolean outcomes of the deterministic hard-safety and non-regression checks.
Approve only conservative, well-justified edits with a favourable risk profile. Your approval cannot override a failed
deterministic check.
OUTPUT CONTRACT: {"approve": bool, "reason": str, "risks": [str]}
"""


def bounds_block() -> Dict[str, Any]:
    return _bounds()


def attack_types() -> list:
    return list(ATTACK_TYPES)
