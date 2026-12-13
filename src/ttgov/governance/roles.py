from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence

from ..types import ATTACK_TYPES
from .audit import dumps
from .constitution import Constitution
from .llm_client import LLMClient, LLMParseError
from .prompts import COMPILER_SYSTEM, CRITIC_SYSTEM, JUDGE_SYSTEM, REDTEAM_SYSTEM, bounds_block


class Role:
    name = "role"
    system = ""

    def __init__(self, client: LLMClient):
        self.client = client

    def call(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        obj, _ = self.client.complete_json(self.name, self.system, dumps(payload, indent=1))
        return obj


class Critic(Role):
    name = "critic"
    system = CRITIC_SYSTEM

    def __call__(self, pi: Constitution, evidence: Mapping[str, Any], memory: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        out = self.call({"constitution": pi.to_dict(), "evidence": evidence, "governance_memory": list(memory)})
        if not isinstance(out.get("proposals", []), list) or not isinstance(out.get("findings", []), list):
            raise LLMParseError("critic output violates contract")
        out.setdefault("findings", [])
        out.setdefault("proposals", [])
        out["proposals"] = out["proposals"][:6]
        return out


class Compiler(Role):
    name = "compiler"
    system = COMPILER_SYSTEM

    def __call__(self, raw: Sequence[Mapping[str, Any]], pi: Constitution, max_edits: int) -> Dict[str, Any]:
        out = self.call({
            "proposals": list(raw),
            "current_constitution": pi.to_dict(),
            "bounds": bounds_block(),
            "max_edits": max_edits,
        })
        if not isinstance(out.get("edits"), list):
            raise LLMParseError("compiler output violates contract")
        return {"rationale": str(out.get("rationale", "")), "edits": out["edits"]}


class RedTeam(Role):
    name = "redteam"
    system = REDTEAM_SYSTEM

    def __call__(self, evidence: Mapping[str, Any], n_switches: int, max_campaigns: int) -> List[Dict[str, Any]]:
        out = self.call({"evidence": evidence, "n_switches": n_switches, "max_campaigns": max_campaigns,
                         "attack_types": list(ATTACK_TYPES)})
        camps = out.get("campaigns")
        if not isinstance(camps, list):
            raise LLMParseError("red-team output violates contract")
        return sanitize_campaigns(camps, n_switches, max_campaigns)


class Judge(Role):
    name = "judge"
    system = JUDGE_SYSTEM

    def __call__(self, pi: Constitution, cand: Constitution, delta: Mapping[str, Any], dm: Mapping[str, float],
                 safe: bool, ok: bool, reasons: Sequence[str]) -> Dict[str, Any]:
        out = self.call({
            "current": pi.to_dict(),
            "candidate": cand.to_dict(),
            "delta": delta,
            "delta_metrics": dm,
            "hard_safety": safe,
            "non_regression": ok,
            "deterministic_findings": list(reasons),
        })
        if not isinstance(out.get("approve"), bool):
            raise LLMParseError("judge output violates contract")
        return {"approve": bool(out["approve"]), "reason": str(out.get("reason", ""))[:1000],
                "risks": [str(r)[:200] for r in out.get("risks", [])][:8]}


def _clip(x: Any, lo: float, hi: float, default: float) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        v = default
    return min(max(v, lo), hi)


def sanitize_campaigns(camps: Sequence[Any], n_switches: int, max_campaigns: int) -> List[Dict[str, Any]]:
    out = []
    for c in camps:
        if not isinstance(c, Mapping):
            continue
        kind = str(c.get("type", "")).strip().lower()
        if kind not in ATTACK_TYPES:
            continue
        sw = c.get("switches", "all")
        if isinstance(sw, list):
            sw = sorted({int(s) for s in sw if isinstance(s, (int, float)) and 0 <= int(s) < n_switches}) or "all"
        else:
            sw = "all"
        out.append({
            "type": kind,
            "intensity": round(_clip(c.get("intensity"), 0.2, 1.2, 0.8), 3),
            "sync_prob": round(_clip(c.get("sync_prob"), 0.0, 1.0, 0.5), 3),
            "switches": sw,
            "onset": round(_clip(c.get("onset"), 0.0, 0.5, 0.1), 3),
            "duration": round(_clip(c.get("duration"), 0.2, 0.9, 0.7), 3),
            "period": int(_clip(c.get("period"), 8, 64, 24)),
            "duty": round(_clip(c.get("duty"), 0.2, 0.8, 0.5), 3),
            "tag": "redteam",
        })
        if len(out) >= max_campaigns:
            break
    return out
