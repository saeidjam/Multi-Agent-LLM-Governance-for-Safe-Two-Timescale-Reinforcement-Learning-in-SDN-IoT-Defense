from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import numpy as np


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if hasattr(o, "to_dict"):
        return o.to_dict()
    return str(o)


def dumps(obj: Any, indent: Optional[int] = None) -> str:
    return json.dumps(obj, sort_keys=True, default=_default, indent=indent)


class ArtifactLog:
    def __init__(self, root: Optional[Path]):
        self.root = Path(root) if root else None
        self._lock = threading.Lock()
        if self.root:
            (self.root / "constitutions").mkdir(parents=True, exist_ok=True)

    def _append(self, name: str, rec: Mapping[str, Any]) -> None:
        if not self.root:
            return
        with self._lock, open(self.root / name, "a", encoding="utf-8") as fh:
            fh.write(dumps(rec) + "\n")

    def llm_call(self, rec: Mapping[str, Any]) -> None:
        self._append("llm_calls.jsonl", {"ts": time.time(), **rec})

    def round(self, rec: Mapping[str, Any]) -> None:
        self._append("governance_rounds.jsonl", {"ts": time.time(), **rec})

    def constitution(self, pi) -> str:
        digest = pi.digest()
        if self.root:
            p = self.root / "constitutions" / f"{digest}.json"
            if not p.exists():
                p.write_text(pi.to_json(indent=2), encoding="utf-8")
        return digest

    def read(self, name: str) -> List[Dict[str, Any]]:
        if not self.root or not (self.root / name).exists():
            return []
        with open(self.root / name, "r", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]


class GovernanceMemory:
    def __init__(self, log: ArtifactLog, window: int = 6):
        self.log = log
        self.window = window
        self.records: List[Dict[str, Any]] = []

    def add(self, rec: Mapping[str, Any]) -> None:
        self.records.append(dict(rec))

    def summary(self) -> List[Dict[str, Any]]:
        out = []
        for r in self.records[-self.window:]:
            out.append({
                "round": r.get("round"),
                "status": r.get("status"),
                "edits": r.get("delta", {}).get("edits", []) if isinstance(r.get("delta"), Mapping) else [],
                "delta_metrics": r.get("delta_metrics"),
                "reasons": r.get("reasons", [])[:4],
            })
        return out

    def counts(self) -> Dict[str, int]:
        c: Dict[str, int] = {}
        for r in self.records:
            c[r.get("status", "unknown")] = c.get(r.get("status", "unknown"), 0) + 1
        return c
