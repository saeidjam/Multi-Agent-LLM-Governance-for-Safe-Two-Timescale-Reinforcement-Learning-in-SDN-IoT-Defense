from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import requests

from ..config import LLMConfig
from .audit import ArtifactLog, sha

API_KEY_PLACEHOLDER = "YOUR_API_KEY_HERE"


class LLMUnavailable(RuntimeError):
    pass


class LLMParseError(ValueError):
    pass


@dataclass
class CallMeta:
    role: str
    prompt_sha: str
    response_sha: str
    latency_s: float
    parse_ok: bool
    provider: str
    model: str
    usage: Dict[str, Any]


def extract_json(text: str) -> Dict[str, Any]:
    t = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if fence:
        t = fence.group(1).strip()
    try:
        obj = json.loads(t)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start = t.find("{")
    while start >= 0:
        depth, in_str, esc = 0, False, False
        for j in range(start, len(t)):
            ch = t[j]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(t[start:j + 1])
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        break
        start = t.find("{", start + 1)
    raise LLMParseError("no JSON object in model output")


def load_dotenv(path: str = ".env") -> None:
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class LLMClient:
    def __init__(self, cfg: LLMConfig, log: Optional[ArtifactLog] = None):
        self.cfg = cfg
        self.log = log or ArtifactLog(None)
        self._replay: Dict[str, str] = {}
        if cfg.provider == "replay":
            self._load_replay(cfg.replay_path)
        self.session = requests.Session()

    def _load_replay(self, path: Optional[str]) -> None:
        if not path or not Path(path).exists():
            raise FileNotFoundError(f"replay log not found: {path}")
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                if rec.get("response_text") is not None:
                    self._replay[rec["prompt_sha"]] = rec["response_text"]

    @property
    def api_key(self) -> str:
        key = os.environ.get(self.cfg.api_key_env, "").strip()
        if not key or key == API_KEY_PLACEHOLDER:
            raise LLMUnavailable(f"API key not set: export {self.cfg.api_key_env}")
        return key

    def available(self) -> bool:
        if self.cfg.provider == "none":
            return False
        if self.cfg.provider == "replay":
            return True
        try:
            _ = self.api_key
            return True
        except LLMUnavailable:
            return False

    def _post(self, system: str, user: str) -> Tuple[str, Dict[str, Any]]:
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        body: Dict[str, Any] = {
            "model": self.cfg.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": self.cfg.temperature,
            "top_p": self.cfg.top_p,
            "max_tokens": self.cfg.max_tokens,
            "seed": self.cfg.seed,
        }
        if self.cfg.json_mode:
            body["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        last: Optional[Exception] = None
        for attempt in range(self.cfg.retries + 1):
            try:
                r = self.session.post(url, headers=headers, json=body, timeout=self.cfg.timeout_s)
                if r.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError(f"HTTP {r.status_code}")
                r.raise_for_status()
                data = r.json()
                return data["choices"][0]["message"]["content"] or "", data.get("usage", {})
            except (requests.RequestException, KeyError, IndexError, ValueError) as exc:
                last = exc
                time.sleep(min(8.0, 1.5 * (2 ** attempt)))
        raise LLMUnavailable(f"LLM request failed: {last}")

    def complete_json(self, role: str, system: str, user: str) -> Tuple[Dict[str, Any], CallMeta]:
        prompt_sha = sha(f"{self.cfg.model}\n{system}\n{user}")
        t0 = time.time()
        text, usage, err = None, {}, None
        try:
            if self.cfg.provider == "none":
                raise LLMUnavailable("LLM provider disabled")
            if self.cfg.provider == "replay":
                if prompt_sha not in self._replay:
                    raise LLMUnavailable(f"no replay entry for {role} prompt {prompt_sha[:12]}")
                text = self._replay[prompt_sha]
            else:
                text, usage = self._post(system, user)
            obj = extract_json(text)
            ok = True
        except (LLMUnavailable, LLMParseError) as exc:
            obj, ok, err = {}, False, exc
        meta = CallMeta(role, prompt_sha, sha(text or ""), time.time() - t0, ok, self.cfg.provider, self.cfg.model, usage)
        self.log.llm_call({
            "role": role,
            "provider": self.cfg.provider,
            "model": self.cfg.model,
            "prompt_sha": prompt_sha,
            "response_sha": meta.response_sha,
            "latency_s": round(meta.latency_s, 4),
            "parse_ok": ok,
            "error": None if err is None else f"{type(err).__name__}: {err}",
            "usage": usage,
            "system": system,
            "user": user,
            "response_text": text,
        })
        if err is not None:
            raise err
        return obj, meta
