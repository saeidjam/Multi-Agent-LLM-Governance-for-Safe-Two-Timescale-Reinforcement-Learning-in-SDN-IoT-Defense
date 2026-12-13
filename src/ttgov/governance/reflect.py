from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ..config import Config
from ..rl.ppo import IndependentPPO
from .audit import ArtifactLog, GovernanceMemory
from .constitution import Constitution, MergeError, deduplicate, hard_safety, merge, normalize, schema_check
from .evidence import summarize_trace
from .llm_client import LLMClient, LLMParseError, LLMUnavailable
from .roles import Compiler, Critic, Judge, RedTeam
from .validation import evaluate_policy, merge_campaigns, metric_delta, non_regression


@dataclass
class GovernanceOutcome:
    round: int
    status: str
    pi_next: Constitution
    delta: Dict[str, Any] = field(default_factory=dict)
    delta_metrics: Dict[str, float] = field(default_factory=dict)
    safe: Optional[bool] = None
    ok: Optional[bool] = None
    approve: Optional[bool] = None
    reasons: List[str] = field(default_factory=list)
    components: Dict[str, int] = field(default_factory=dict)
    elapsed_s: float = 0.0

    @property
    def accepted(self) -> bool:
        return self.status == "accepted"


class Governor:
    def __init__(self, cfg: Config, log: ArtifactLog, client: Optional[LLMClient] = None):
        self.cfg = cfg
        self.log = log
        self.client = client or LLMClient(cfg.governance.llm, log)
        self.critic = Critic(self.client)
        self.compiler = Compiler(self.client)
        self.redteam = RedTeam(self.client)
        self.judge = Judge(self.client)
        self.memory = GovernanceMemory(log, cfg.governance.memory_window)
        self.rounds = 0

    def _finish(self, out: GovernanceOutcome, rec: Dict[str, Any], t0: float) -> GovernanceOutcome:
        out.elapsed_s = time.time() - t0
        rec.update({
            "round": out.round,
            "status": out.status,
            "pi_next": self.log.constitution(out.pi_next),
            "delta": out.delta,
            "delta_metrics": out.delta_metrics,
            "safe": out.safe,
            "ok": out.ok,
            "approve": out.approve,
            "reasons": out.reasons,
            "components": out.components,
            "elapsed_s": round(out.elapsed_s, 3),
        })
        self.log.round(rec)
        self.memory.add(rec)
        return out

    def reflect(self, pi_k: Constitution, trace: Sequence[Mapping[str, Any]], learner: IndependentPPO,
                step: int) -> GovernanceOutcome:
        cfg, g = self.cfg, self.cfg.governance
        t0 = time.time()
        self.rounds += 1
        k = self.rounds
        rec: Dict[str, Any] = {"step": step, "pi_k": self.log.constitution(pi_k)}
        retain = lambda status, reasons: GovernanceOutcome(k, status, pi_k, reasons=list(reasons))
        evidence = summarize_trace(trace, pi_k, cfg.env.controller_buffer, cfg.env.controller_service_rate * cfg.env.dt,
                                   g.cvar_alpha)
        rec["evidence"] = evidence
        if not self.client.available():
            return self._finish(retain("unavailable", ["LLM unavailable: fail-closed"]), rec, t0)
        try:
            insight = self.critic(pi_k, evidence, self.memory.summary())
            rec["insight"] = insight
            raw = insight.get("proposals", [])
            if insight.get("no_change") and not raw:
                return self._finish(retain("no_change", ["critic reported no actionable failure"]), rec, t0)
            delta = self.compiler(raw, pi_k, g.max_edits)
        except LLMUnavailable as exc:
            return self._finish(retain("unavailable", [str(exc)]), rec, t0)
        except LLMParseError as exc:
            return self._finish(retain("invalid", [f"parse: {exc}"]), rec, t0)
        rec["delta_raw"] = delta
        delta = deduplicate(normalize(delta), pi_k)
        valid, errs = schema_check(delta, g.max_edits)
        if not valid:
            out = retain("no_change" if errs == ["empty edit list"] else "invalid", errs)
            out.delta = delta
            return self._finish(out, rec, t0)
        try:
            cand, report = merge(pi_k, delta, g.max_threshold_step, g.max_weight_step)
        except (MergeError, KeyError, ValueError) as exc:
            out = retain("merge_failed", [str(exc)])
            out.delta = delta
            return self._finish(out, rec, t0)
        rec["merge"] = {"clipped": report.clipped, "components": report.components, "candidate": self.log.constitution(cand)}
        try:
            generated = self.redteam(evidence, cfg.env.n_switches, g.campaign_max)
        except (LLMUnavailable, LLMParseError) as exc:
            generated = []
            rec["redteam_error"] = str(exc)
        campaigns = merge_campaigns(g.fixed_campaigns, generated, g.campaign_max)
        rec["campaigns"] = campaigns
        seed = g.campaign_seed + 1009 * k
        m_k, rows_k = evaluate_policy(cfg, pi_k, campaigns, learner=learner, seed=seed)
        m_c, rows_c = evaluate_policy(cfg, cand, campaigns, learner=learner, seed=seed)
        dm = metric_delta(m_c, m_k)
        rec.update({"M_k": m_k, "M_cand": m_c, "rows_k": rows_k, "rows_cand": rows_c})
        sr = hard_safety(cand, cfg.env.controller_service_rate, cfg.env.dt, cfg.env.controller_buffer)
        ok, nr_reasons = non_regression(dm, g.eps_f1, g.eps_rtt, g.eps_ctrl)
        reasons = list(sr.violations) + nr_reasons
        try:
            verdict = self.judge(pi_k, cand, delta, dm, sr.safe, ok, reasons)
        except (LLMUnavailable, LLMParseError) as exc:
            verdict = {"approve": False, "reason": f"judge failure: {exc}", "risks": []}
        rec["judge"] = verdict
        approve = bool(verdict["approve"])
        accepted = approve and sr.safe and ok
        if not approve:
            reasons.append(f"judge: {verdict.get('reason', '')}")
        out = GovernanceOutcome(
            round=k,
            status="accepted" if accepted else "rejected",
            pi_next=cand if accepted else pi_k,
            delta=delta,
            delta_metrics=dm,
            safe=sr.safe,
            ok=ok,
            approve=approve,
            reasons=reasons,
            components=report.components,
        )
        return self._finish(out, rec, t0)
