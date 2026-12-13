from __future__ import annotations

import copy
import hashlib
import itertools
import json
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..types import ACTIONS, ALWAYS_ADMISSIBLE, CONTEXT_KEYS, FAMILIES, KAPPA, Action

CMP = {
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
}

THRESHOLD_BOUNDS: Dict[str, Tuple[float, float]] = {
    "backlog_soft": (8.0, 56.0),
    "backlog_hard": (16.0, 62.0),
    "ctrl_util_max": (0.5, 1.0),
    "flow_pressure_max": (0.5, 0.98),
    "packetin_max": (1.0, 20.0),
    "actuation_max": (0.2, 0.95),
    "tail_backlog": (0.4, 0.95),
}

WEIGHT_BOUNDS: Dict[str, Tuple[float, float]] = {
    "sec": (0.5, 3.0),
    "lat": (0.0, 2.0),
    "ctrl": (0.0, 3.0),
    "cost": (0.0, 2.0),
}

PATCH_BOUNDS: Dict[str, Tuple[float, float]] = {
    "flowmod_budget": (1.0, 16.0),
    "meter_budget": (1.0, 8.0),
    "tail_penalty": (0.0, 5.0),
    "heavy_cooldown": (0.0, 16.0),
}

ACTION_COST_BOUNDS = (0.0, 1.0)
FALLBACK_BIAS_BOUNDS = (0.0, 1.0)
CONTEXT_DELTA_BOUNDS = (-1.0, 1.0)
CONTEXT_BOUNDS: Dict[str, Tuple[float, float]] = {
    "backlog": (0.0, 64.0),
    "ctrl_util": (0.0, 1.0),
    "packetin": (0.0, 30.0),
    "flow_pressure": (0.0, 1.5),
    "queue": (0.0, 1.5),
    "actuation": (0.0, 1.0),
    "entropy": (0.0, 1.0),
    "diversity": (0.0, 1.0),
    "rate": (0.0, 3.0),
    "pending_rules": (0.0, 64.0),
}

STRENGTH: Dict[Action, float] = {
    Action.ALLOW: 0.0,
    Action.ALERT: 0.1,
    Action.MIRROR: 0.2,
    Action.RATE_LIMIT: 0.6,
    Action.DROP_FLOW: 0.9,
    Action.QUARANTINE: 1.0,
}

MAX_MASK_RULES = 24
MAX_CONTEXT_WEIGHTS = 8


class MergeError(ValueError):
    pass


@dataclass(frozen=True)
class Condition:
    key: str
    cmp: str
    value: Any

    def resolve(self, tau: Mapping[str, float]) -> float:
        v = self.value
        if isinstance(v, str):
            ref = v.split(".", 1)[1] if v.startswith("tau.") else v
            if ref not in tau:
                raise KeyError(f"unresolved threshold reference: {v}")
            return float(tau[ref])
        return float(v)

    def holds(self, ctx: Mapping[str, float], tau: Mapping[str, float]) -> bool:
        return CMP[self.cmp](float(ctx.get(self.key, 0.0)), self.resolve(tau))

    def to_dict(self) -> Dict[str, Any]:
        return {"key": self.key, "cmp": self.cmp, "value": self.value}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Condition":
        key = str(d["key"]).strip().lower()
        cmp = str(d.get("cmp", ">")).strip()
        if key not in CONTEXT_KEYS:
            raise ValueError(f"unknown context key: {key}")
        if cmp not in CMP:
            raise ValueError(f"unknown comparator: {cmp}")
        val = d["value"]
        if isinstance(val, str) and not val.startswith("tau."):
            try:
                val = float(val)
            except ValueError:
                val = f"tau.{val}"
        if isinstance(val, str) and val.split(".", 1)[1] not in THRESHOLD_BOUNDS:
            raise ValueError(f"unknown threshold reference: {val}")
        if not isinstance(val, str):
            lo, hi = CONTEXT_BOUNDS[key]
            val = round(min(max(float(val), lo), hi), 4)
        return cls(key=key, cmp=cmp, value=val)


@dataclass(frozen=True)
class MaskRule:
    id: str
    family: str
    actions: FrozenSet[Action]
    when: Tuple[Condition, ...]
    locked: bool = False
    origin: str = "base"

    def active(self, ctx: Mapping[str, float], tau: Mapping[str, float]) -> bool:
        return all(c.holds(ctx, tau) for c in self.when)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "family": self.family,
            "actions": sorted(a.name for a in self.actions),
            "when": [c.to_dict() for c in self.when],
            "locked": self.locked,
            "origin": self.origin,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "MaskRule":
        fam = str(d.get("family", "")).strip().lower()
        if fam not in FAMILIES:
            raise ValueError(f"unknown action family: {fam}")
        acts = d.get("actions") or sorted(a.name for a in FAMILIES[fam])
        actions = frozenset(Action.parse(a) for a in acts)
        if not actions <= FAMILIES[fam]:
            raise ValueError(f"actions {sorted(a.name for a in actions)} outside family {fam}")
        actions = actions - ALWAYS_ADMISSIBLE
        if not actions:
            raise ValueError("mask rule targets no maskable action")
        when = tuple(Condition.from_dict(c) for c in d.get("when", []))
        if not 1 <= len(when) <= 3:
            raise ValueError("mask rule needs 1..3 conditions")
        return cls(
            id=str(d["id"]),
            family=fam,
            actions=actions,
            when=when,
            locked=bool(d.get("locked", False)),
            origin=str(d.get("origin", "llm")),
        )


@dataclass(frozen=True)
class ContextWeight:
    id: str
    when: Tuple[Condition, ...]
    deltas: Tuple[Tuple[str, float], ...]

    def to_dict(self) -> Dict[str, Any]:
        return {"id": self.id, "when": [c.to_dict() for c in self.when], "deltas": dict(self.deltas)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ContextWeight":
        when = tuple(Condition.from_dict(c) for c in d.get("when", []))
        if not 1 <= len(when) <= 3:
            raise ValueError("context weight needs 1..3 conditions")
        deltas = []
        for k, v in dict(d.get("deltas", {})).items():
            k = str(k).lower()
            if k not in WEIGHT_BOUNDS:
                raise ValueError(f"unknown weight: {k}")
            lo, hi = CONTEXT_DELTA_BOUNDS
            deltas.append((k, round(min(max(float(v), lo), hi), 4)))
        if not deltas:
            raise ValueError("context weight without deltas")
        return cls(id=str(d["id"]), when=when, deltas=tuple(sorted(deltas)))


def _default_masks() -> List[MaskRule]:
    raw = [
        {"id": "base.overload_heavy", "family": "heavy", "when": [{"key": "backlog", "cmp": ">=", "value": "tau.backlog_hard"}], "locked": True, "origin": "base"},
        {"id": "base.saturation_heavy", "family": "heavy", "when": [{"key": "backlog", "cmp": ">=", "value": "tau.backlog_soft"}, {"key": "ctrl_util", "cmp": ">=", "value": "tau.ctrl_util_max"}], "origin": "base"},
        {"id": "base.flowtable_install", "family": "rule_install", "when": [{"key": "flow_pressure", "cmp": ">=", "value": "tau.flow_pressure_max"}], "locked": True, "origin": "base"},
        {"id": "base.actuation_heavy", "family": "heavy", "when": [{"key": "actuation", "cmp": ">=", "value": "tau.actuation_max"}], "origin": "base"},
        {"id": "base.packetin_quarantine", "family": "heavy", "actions": ["QUARANTINE"], "when": [{"key": "packetin", "cmp": ">=", "value": "tau.packetin_max"}, {"key": "backlog", "cmp": ">=", "value": "tau.backlog_soft"}], "origin": "base"},
    ]
    return [MaskRule.from_dict(r) for r in raw]


@dataclass
class Constitution:
    masks: List[MaskRule] = field(default_factory=_default_masks)
    tau: Dict[str, float] = field(default_factory=lambda: {
        "backlog_soft": 32.0,
        "backlog_hard": 48.0,
        "ctrl_util_max": 0.9,
        "flow_pressure_max": 0.85,
        "packetin_max": 6.0,
        "actuation_max": 0.6,
        "tail_backlog": 0.7,
    })
    w: Dict[str, float] = field(default_factory=lambda: {"sec": 1.0, "lat": 0.5, "ctrl": 0.6, "cost": 0.4})
    chi: Dict[str, Any] = field(default_factory=lambda: {
        "flowmod_budget": 6.0,
        "meter_budget": 4.0,
        "tail_penalty": 1.0,
        "heavy_cooldown": 0.0,
        "action_cost": {a.name: 0.0 for a in ACTIONS},
        "fallback_bias": {a.name: 0.0 for a in ACTIONS},
        "context_weights": [],
    })
    version: int = 0
    parent: Optional[str] = None

    def admissible(self, ctx: Mapping[str, float]) -> FrozenSet[Action]:
        blocked = set()
        for rule in self.masks:
            if rule.active(ctx, self.tau):
                blocked |= rule.actions
        allowed = frozenset(a for a in ACTIONS if a not in blocked) | ALWAYS_ADMISSIBLE
        return allowed

    def mask_vector(self, ctx: Mapping[str, float]) -> List[float]:
        allowed = self.admissible(ctx)
        return [1.0 if a in allowed else 0.0 for a in ACTIONS]

    def active_rules(self, ctx: Mapping[str, float]) -> List[str]:
        return [r.id for r in self.masks if r.active(ctx, self.tau)]

    def substitution_cost(self, a: Action, b: Action) -> float:
        bias = float(self.chi.get("fallback_bias", {}).get(a.name, 0.0))
        return abs(STRENGTH[a] - STRENGTH[b]) + 0.25 * max(0.0, KAPPA[a] - KAPPA[b]) + bias + 1e-3 * KAPPA[a]

    def weights(self, gctx: Optional[Mapping[str, float]] = None) -> Dict[str, float]:
        w = dict(self.w)
        if gctx is not None:
            for cw in self.context_weights():
                if all(c.holds(gctx, self.tau) for c in cw.when):
                    for k, dv in cw.deltas:
                        w[k] = w[k] + dv
        for k, (lo, hi) in WEIGHT_BOUNDS.items():
            w[k] = min(max(w[k], lo), hi)
        return w

    def context_weights(self) -> List[ContextWeight]:
        return [ContextWeight.from_dict(d) for d in self.chi.get("context_weights", [])]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "parent": self.parent,
            "masks": [m.to_dict() for m in sorted(self.masks, key=lambda r: r.id)],
            "tau": {k: round(float(v), 4) for k, v in sorted(self.tau.items())},
            "w": {k: round(float(v), 4) for k, v in sorted(self.w.items())},
            "chi": _canon(self.chi),
        }

    def digest(self) -> str:
        body = {k: v for k, v in self.to_dict().items() if k not in ("version", "parent")}
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]

    def to_json(self, indent: Optional[int] = None) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=indent)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Constitution":
        base = cls()
        if not d:
            return base
        masks = [MaskRule.from_dict(m) for m in d.get("masks", [])] if "masks" in d else base.masks
        tau = dict(base.tau)
        tau.update({k: float(v) for k, v in d.get("tau", {}).items()})
        w = dict(base.w)
        w.update({k: float(v) for k, v in d.get("w", {}).items()})
        chi = copy.deepcopy(base.chi)
        for k, v in d.get("chi", {}).items():
            if isinstance(v, dict) and isinstance(chi.get(k), dict):
                chi[k].update(v)
            else:
                chi[k] = copy.deepcopy(v)
        return cls(masks=masks, tau=tau, w=w, chi=chi, version=int(d.get("version", 0)), parent=d.get("parent"))

    def copy(self) -> "Constitution":
        return Constitution.from_dict(self.to_dict())

    @classmethod
    def permissive(cls) -> "Constitution":
        c = cls()
        c.masks = []
        c.chi["flowmod_budget"] = PATCH_BOUNDS["flowmod_budget"][1]
        c.chi["meter_budget"] = PATCH_BOUNDS["meter_budget"][1]
        c.chi["tail_penalty"] = 0.0
        return c


def _canon(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _canon(x[k]) for k in sorted(x)}
    if isinstance(x, list):
        items = [_canon(i) for i in x]
        if items and all(isinstance(i, dict) and "id" in i for i in items):
            items = sorted(items, key=lambda i: i["id"])
        return items
    if isinstance(x, float):
        return round(x, 4)
    return x


OP_CLASS = {
    "mask_add": 1,
    "mask_remove": 1,
    "mask_update": 1,
    "threshold_set": 2,
    "threshold_scale": 2,
    "weight_set": 3,
    "weight_scale": 3,
    "patch_set": 3,
    "action_cost_set": 3,
    "fallback_bias_set": 3,
    "context_weight_add": 3,
    "context_weight_remove": 3,
}

OP_FIELDS: Dict[str, Tuple[Tuple[str, type], ...]] = {
    "mask_add": (("id", str), ("family", str), ("when", list)),
    "mask_remove": (("id", str),),
    "mask_update": (("id", str), ("when", list)),
    "threshold_set": (("key", str), ("value", (int, float))),
    "threshold_scale": (("key", str), ("factor", (int, float))),
    "weight_set": (("key", str), ("value", (int, float))),
    "weight_scale": (("key", str), ("factor", (int, float))),
    "patch_set": (("key", str), ("value", (int, float))),
    "action_cost_set": (("action", str), ("value", (int, float))),
    "fallback_bias_set": (("action", str), ("value", (int, float))),
    "context_weight_add": (("id", str), ("when", list), ("deltas", dict)),
    "context_weight_remove": (("id", str),),
}


def edit_target(e: Mapping[str, Any]) -> Tuple[str, str]:
    op = e["op"]
    if op.startswith("mask"):
        return ("mask", str(e.get("id")))
    if op.startswith("threshold"):
        return ("tau", str(e.get("key")))
    if op.startswith("weight"):
        return ("w", str(e.get("key")))
    if op == "patch_set":
        return ("chi", str(e.get("key")))
    if op == "action_cost_set":
        return ("action_cost", str(e.get("action")).upper())
    if op == "fallback_bias_set":
        return ("fallback_bias", str(e.get("action")).upper())
    return ("context_weight", str(e.get("id")))


def schema_check(delta: Mapping[str, Any], max_edits: int) -> Tuple[bool, List[str]]:
    errs: List[str] = []
    if not isinstance(delta, Mapping):
        return False, ["delta is not an object"]
    edits = delta.get("edits")
    if not isinstance(edits, list):
        return False, ["missing edits list"]
    if len(edits) == 0:
        errs.append("empty edit list")
    if len(edits) > max_edits:
        errs.append(f"too many edits: {len(edits)} > {max_edits}")
    for j, e in enumerate(edits):
        if not isinstance(e, Mapping):
            errs.append(f"edit[{j}] not an object")
            continue
        op = e.get("op")
        if op not in OP_FIELDS:
            errs.append(f"edit[{j}] unknown op {op}")
            continue
        for name, typ in OP_FIELDS[op]:
            if name not in e:
                errs.append(f"edit[{j}] missing {name}")
            elif not isinstance(e[name], typ) or isinstance(e[name], bool):
                errs.append(f"edit[{j}] field {name} has wrong type")
        try:
            if op in ("mask_add", "mask_update"):
                for c in e.get("when", []):
                    Condition.from_dict(c)
                if op == "mask_add":
                    MaskRule.from_dict({**e, "origin": "llm"})
            if op in ("threshold_set", "threshold_scale") and e.get("key") not in THRESHOLD_BOUNDS:
                errs.append(f"edit[{j}] unknown threshold {e.get('key')}")
            if op in ("weight_set", "weight_scale") and e.get("key") not in WEIGHT_BOUNDS:
                errs.append(f"edit[{j}] unknown weight {e.get('key')}")
            if op == "patch_set" and e.get("key") not in PATCH_BOUNDS:
                errs.append(f"edit[{j}] unknown patch {e.get('key')}")
            if op in ("action_cost_set", "fallback_bias_set"):
                Action.parse(e.get("action"))
            if op == "context_weight_add":
                ContextWeight.from_dict(e)
            if op.endswith("_scale") and not (0.25 <= float(e.get("factor", 1.0)) <= 4.0):
                errs.append(f"edit[{j}] scale factor out of range")
        except (KeyError, ValueError, TypeError) as exc:
            errs.append(f"edit[{j}] {exc}")
    return (not errs), errs


def normalize(delta: Mapping[str, Any]) -> Dict[str, Any]:
    out = []
    for e in delta.get("edits", []) or []:
        if not isinstance(e, Mapping):
            out.append(e)
            continue
        e = {str(k).strip().lower(): v for k, v in e.items()}
        if "op" in e:
            e["op"] = str(e["op"]).strip().lower()
        for k in ("key", "family"):
            if isinstance(e.get(k), str):
                e[k] = e[k].strip().lower()
        if isinstance(e.get("action"), str):
            e["action"] = e["action"].strip().upper()
        if isinstance(e.get("actions"), list):
            e["actions"] = sorted({str(a).strip().upper() for a in e["actions"]})
        if isinstance(e.get("id"), str):
            e["id"] = e["id"].strip()
            if e.get("op") in ("mask_add", "context_weight_add") and not e["id"].startswith(("llm.", "base.")):
                e["id"] = "llm." + e["id"]
        for k in ("value", "factor"):
            if isinstance(e.get(k), (int, float)) and not isinstance(e.get(k), bool):
                e[k] = round(float(e[k]), 4)
            elif isinstance(e.get(k), str):
                try:
                    e[k] = round(float(e[k]), 4)
                except ValueError:
                    pass
        if isinstance(e.get("when"), list):
            conds = []
            for c in e["when"]:
                if isinstance(c, Mapping):
                    c = {str(k).strip().lower(): v for k, v in c.items()}
                    if isinstance(c.get("key"), str):
                        c["key"] = c["key"].strip().lower()
                    conds.append(c)
            e["when"] = sorted(conds, key=lambda c: (str(c.get("key")), str(c.get("cmp")), str(c.get("value"))))
        if isinstance(e.get("deltas"), Mapping):
            e["deltas"] = {str(k).lower(): v for k, v in sorted(e["deltas"].items())}
        out.append(e)
    return {"rationale": str(delta.get("rationale", ""))[:2000], "edits": out}


def deduplicate(delta: Mapping[str, Any], base: Optional[Constitution] = None) -> Dict[str, Any]:
    seen = set()
    out = []
    for e in delta.get("edits", []):
        key = json.dumps(e, sort_keys=True, default=str)
        if key in seen:
            continue
        seen.add(key)
        if base is not None and _is_noop(e, base):
            continue
        out.append(e)
    return {"rationale": delta.get("rationale", ""), "edits": out}


def _is_noop(e: Mapping[str, Any], base: Constitution) -> bool:
    op = e.get("op")
    try:
        if op == "threshold_set":
            return abs(base.tau[e["key"]] - float(e["value"])) < 1e-6
        if op == "weight_set":
            return abs(base.w[e["key"]] - float(e["value"])) < 1e-6
        if op in ("threshold_scale", "weight_scale"):
            return abs(float(e["factor"]) - 1.0) < 1e-6
        if op == "patch_set":
            return abs(float(base.chi[e["key"]]) - float(e["value"])) < 1e-6
    except (KeyError, TypeError, ValueError):
        return False
    return False


@dataclass
class MergeReport:
    applied: List[Dict[str, Any]] = field(default_factory=list)
    clipped: List[str] = field(default_factory=list)
    components: Dict[str, int] = field(default_factory=lambda: {"mask": 0, "threshold": 0, "reward": 0, "cap": 0})


def merge(base: Constitution, delta: Mapping[str, Any], max_threshold_step: float = 0.35,
          max_weight_step: float = 0.5) -> Tuple[Constitution, MergeReport]:
    edits = list(delta.get("edits", []))
    targets: Dict[Tuple[str, str], str] = {}
    for e in edits:
        t = edit_target(e)
        if t in targets and targets[t] != e["op"]:
            raise MergeError(f"conflicting edits on {t}: {targets[t]} vs {e['op']}")
        if t in targets:
            raise MergeError(f"duplicate edit on {t}")
        targets[t] = e["op"]
    cand = base.copy()
    report = MergeReport()
    masks = {m.id: m for m in cand.masks}
    for e in sorted(edits, key=lambda e: (OP_CLASS[e["op"]], json.dumps(e, sort_keys=True, default=str))):
        op = e["op"]
        if op == "mask_add":
            if e["id"] in masks:
                raise MergeError(f"mask id exists: {e['id']}")
            rule = MaskRule.from_dict({**e, "origin": "llm", "locked": False})
            if any(r.actions == rule.actions and r.when == rule.when for r in masks.values()):
                raise MergeError(f"mask duplicates existing rule: {e['id']}")
            masks[rule.id] = rule
            report.components["mask"] += 1
        elif op == "mask_remove":
            if e["id"] not in masks:
                raise MergeError(f"unknown mask: {e['id']}")
            if masks[e["id"]].locked:
                raise MergeError(f"locked mask cannot be removed: {e['id']}")
            del masks[e["id"]]
            report.components["mask"] += 1
        elif op == "mask_update":
            if e["id"] not in masks:
                raise MergeError(f"unknown mask: {e['id']}")
            old = masks[e["id"]]
            when = tuple(Condition.from_dict(c) for c in e["when"])
            if not 1 <= len(when) <= 3:
                raise MergeError("mask update needs 1..3 conditions")
            if old.locked and not _tightens(old.when, when, cand.tau):
                raise MergeError(f"locked mask may only be tightened: {e['id']}")
            masks[old.id] = MaskRule(old.id, old.family, old.actions, when, old.locked, old.origin)
            report.components["mask"] += 1
        elif op in ("threshold_set", "threshold_scale"):
            k = e["key"]
            lo, hi = THRESHOLD_BOUNDS[k]
            old = cand.tau[k]
            new = float(e["value"]) if op == "threshold_set" else old * float(e["factor"])
            step = max_threshold_step * (hi - lo)
            bounded = min(max(new, old - step, lo), old + step, hi)
            if abs(bounded - new) > 1e-9:
                report.clipped.append(f"tau.{k}")
            cand.tau[k] = round(bounded, 4)
            report.components["threshold"] += 1
        elif op in ("weight_set", "weight_scale"):
            k = e["key"]
            lo, hi = WEIGHT_BOUNDS[k]
            old = cand.w[k]
            new = float(e["value"]) if op == "weight_set" else old * float(e["factor"])
            bounded = min(max(new, old - max_weight_step, lo), old + max_weight_step, hi)
            if abs(bounded - new) > 1e-9:
                report.clipped.append(f"w.{k}")
            cand.w[k] = round(bounded, 4)
            report.components["reward"] += 1
        elif op == "patch_set":
            k = e["key"]
            lo, hi = PATCH_BOUNDS[k]
            new = float(e["value"])
            bounded = min(max(new, lo), hi)
            if abs(bounded - new) > 1e-9:
                report.clipped.append(f"chi.{k}")
            cand.chi[k] = round(bounded, 4)
            report.components["cap" if k.endswith(("budget", "cooldown")) else "reward"] += 1
        elif op in ("action_cost_set", "fallback_bias_set"):
            table = "action_cost" if op == "action_cost_set" else "fallback_bias"
            lo, hi = ACTION_COST_BOUNDS if table == "action_cost" else FALLBACK_BIAS_BOUNDS
            a = Action.parse(e["action"]).name
            new = float(e["value"])
            bounded = min(max(new, lo), hi)
            if abs(bounded - new) > 1e-9:
                report.clipped.append(f"chi.{table}.{a}")
            cand.chi[table][a] = round(bounded, 4)
            report.components["reward" if table == "action_cost" else "cap"] += 1
        elif op == "context_weight_add":
            cws = {c["id"]: c for c in cand.chi.get("context_weights", [])}
            if e["id"] in cws:
                raise MergeError(f"context weight exists: {e['id']}")
            cw = ContextWeight.from_dict(e)
            cws[cw.id] = cw.to_dict()
            if len(cws) > MAX_CONTEXT_WEIGHTS:
                raise MergeError("too many context weights")
            cand.chi["context_weights"] = [cws[k] for k in sorted(cws)]
            report.components["reward"] += 1
        elif op == "context_weight_remove":
            cws = {c["id"]: c for c in cand.chi.get("context_weights", [])}
            if e["id"] not in cws:
                raise MergeError(f"unknown context weight: {e['id']}")
            del cws[e["id"]]
            cand.chi["context_weights"] = [cws[k] for k in sorted(cws)]
            report.components["reward"] += 1
        report.applied.append(dict(e))
    if len(masks) > MAX_MASK_RULES:
        raise MergeError("too many mask rules")
    cand.masks = [masks[k] for k in sorted(masks)]
    if cand.tau["backlog_soft"] >= cand.tau["backlog_hard"]:
        raise MergeError("threshold order violated: backlog_soft >= backlog_hard")
    cand.version = base.version + 1
    cand.parent = base.digest()
    return cand, report


def _tightens(old: Sequence[Condition], new: Sequence[Condition], tau: Mapping[str, float]) -> bool:
    if len(new) > len(old):
        return False
    om = {(c.key, c.cmp): c for c in old}
    for c in new:
        o = om.get((c.key, c.cmp))
        if o is None:
            return False
        ov, nv = o.resolve(tau), c.resolve(tau)
        if c.cmp in (">", ">=") and nv > ov:
            return False
        if c.cmp in ("<", "<=") and nv < ov:
            return False
    return True


@dataclass
class SafetyReport:
    safe: bool
    violations: List[str]
    probes: int


def probe_contexts(buffer: float) -> Iterable[Dict[str, float]]:
    grid = {
        "backlog": [0.0, 0.25 * buffer, 0.5 * buffer, 0.75 * buffer, 0.97 * buffer],
        "ctrl_util": [0.2, 0.7, 1.0],
        "flow_pressure": [0.1, 0.6, 0.99],
        "packetin": [0.5, 4.0, 12.0],
        "actuation": [0.0, 0.5, 0.95],
    }
    keys = list(grid)
    for vals in itertools.product(*(grid[k] for k in keys)):
        ctx = dict(zip(keys, vals))
        ctx.update({"queue": 0.5, "entropy": 0.5, "diversity": 0.3, "rate": 0.6, "pending_rules": ctx["backlog"] / 4})
        yield ctx


def hard_safety(pi: Constitution, service_rate: float, dt: float, buffer: float) -> SafetyReport:
    v: List[str] = []
    for k, (lo, hi) in THRESHOLD_BOUNDS.items():
        if k not in pi.tau or not lo - 1e-9 <= pi.tau[k] <= hi + 1e-9:
            v.append(f"threshold {k} out of range")
    if pi.tau.get("backlog_soft", 0) >= pi.tau.get("backlog_hard", 0):
        v.append("backlog_soft must be below backlog_hard")
    if pi.tau.get("backlog_hard", 0) > buffer:
        v.append("backlog_hard exceeds controller buffer")
    for k, (lo, hi) in WEIGHT_BOUNDS.items():
        if k not in pi.w or not lo - 1e-9 <= pi.w[k] <= hi + 1e-9:
            v.append(f"weight {k} out of range")
    for k, (lo, hi) in PATCH_BOUNDS.items():
        val = float(pi.chi.get(k, -1))
        if not lo - 1e-9 <= val <= hi + 1e-9:
            v.append(f"patch {k} out of range")
    jobs_per_step = float(pi.chi.get("flowmod_budget", 0)) * 2.0 + float(pi.chi.get("meter_budget", 0))
    if jobs_per_step > 2.5 * service_rate * dt:
        v.append("actuation caps exceed controller capacity envelope")
    if len(pi.masks) > MAX_MASK_RULES:
        v.append("too many mask rules")
    for m in pi.masks:
        try:
            for c in m.when:
                c.resolve(pi.tau)
        except KeyError as exc:
            v.append(str(exc))
    locked = {m.id for m in pi.masks if m.locked}
    for req in ("base.overload_heavy", "base.flowtable_install"):
        if req not in locked:
            v.append(f"required locked rule missing: {req}")
    n = 0
    calm_ok = False
    try:
        for ctx in probe_contexts(buffer):
            n += 1
            allowed = pi.admissible(ctx)
            if not ALWAYS_ADMISSIBLE <= allowed:
                v.append("always-admissible actions masked")
                break
            if ctx["backlog"] >= 0.95 * buffer and allowed & FAMILIES["heavy"]:
                v.append("heavy actions admissible at controller saturation")
                break
            if ctx["flow_pressure"] >= 0.98 and allowed & FAMILIES["rule_install"]:
                v.append("rule installs admissible at full flow table")
                break
            if ctx["backlog"] == 0.0 and ctx["ctrl_util"] <= 0.2 and ctx["flow_pressure"] <= 0.1 and ctx["actuation"] == 0.0 and ctx["packetin"] <= 0.5:
                if allowed & FAMILIES["containment"]:
                    calm_ok = True
            w = pi.weights(ctx)
            if w["sec"] < WEIGHT_BOUNDS["sec"][0]:
                v.append("security weight collapsed in context")
                break
    except (KeyError, ValueError) as exc:
        v.append(f"probe failure: {exc}")
    if not calm_ok:
        v.append("no containment admissible under nominal load")
    return SafetyReport(safe=not v, violations=v, probes=n)
