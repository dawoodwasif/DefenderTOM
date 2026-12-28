"""OpenAI-compatible chat client: retries, timeouts, shared rate limit, cache, usage log."""
from __future__ import annotations

import os
import random
import time
from pathlib import Path

import requests

from .cache import Cache, request_key


def load_env(path=".env"):
    """Minimal .env reader. Real environment variables win."""
    p = Path(path)
    if p.exists():
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class LLMError(RuntimeError):
    pass


class Client:
    RETRY = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524}

    def __init__(self, model, cfg, cache_path, offline=False):
        """model: entry of configs/models.yaml. offline=True serves cached responses only."""
        load_env()
        self.model, self.cfg, self.offline = model, cfg, offline
        self.base = os.environ.get("LLM_BASE_URL", cfg["base_url"]).rstrip("/")
        self.cache = Cache(cache_path)

    def payload(self, messages):
        m = self.model
        p = {"model": os.environ.get(m.get("env", ""), "") or m["id"], "messages": messages,
             "temperature": m.get("temperature", 0.0), "max_tokens": m.get("max_tokens", 6000)}
        if m.get("seed") is not None:
            p["seed"] = m["seed"]
        if m.get("json_mode"):
            p["response_format"] = {"type": "json_object"}
        p.update(m.get("extra", {}))
        return p

    def chat(self, messages):
        """Returns dict(text, prompt_tokens, completion_tokens, latency, cached, attempts, finish)."""
        p = self.payload(messages)
        k = request_key(p)
        hit = self.cache.get(k)
        if hit is not None:
            return dict(hit, cached=True)
        if self.offline:
            raise LLMError("offline: response is not in the cache")
        key = os.environ.get("LLM_API_KEY", "")
        if not key:
            raise LLMError("LLM_API_KEY is not set. Copy .env.example to .env and fill it in.")
        n = self.cfg.get("max_retries", 6)
        err = None
        for i in range(n):
            self.cache.acquire(p["model"], self.cfg.get("per_minute", 50), self.cfg.get("per_hour", 950))
            t0 = time.time()
            try:
                r = requests.post(self.base + "/chat/completions", json=p, timeout=(20, self.cfg.get("timeout", 300)),
                                  headers={"Authorization": f"Bearer {key}"})
                if r.status_code == 200:
                    j = r.json()
                    ch = j["choices"][0]
                    text = (ch.get("message") or {}).get("content") or ""
                    u = j.get("usage") or {}
                    out = dict(text=text, finish=ch.get("finish_reason"), latency=time.time() - t0, attempts=i + 1,
                               prompt_tokens=u.get("prompt_tokens"), completion_tokens=u.get("completion_tokens"),
                               served_model=j.get("model"))
                    # Cut off by the token limit: retrying repeats it, so hand it on; the caller counts it as malformed.
                    if text.strip() or ch.get("finish_reason") == "length":
                        self.cache.put(k, p["model"], out)
                        return dict(out, cached=False)
                    err = f"empty content (finish_reason={ch.get('finish_reason')})"
                elif r.status_code in self.RETRY:
                    err = f"HTTP {r.status_code}"
                    ra = r.headers.get("Retry-After", "")
                    if ra.isdigit():
                        time.sleep(min(int(ra), 120))
                elif r.status_code in (401, 403):
                    raise LLMError(f"HTTP {r.status_code}: check LLM_API_KEY and that the VPN is connected")
                else:
                    raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")
            except (requests.ConnectionError, requests.Timeout, ValueError, KeyError, IndexError) as e:
                err = f"{type(e).__name__}"
            time.sleep(min(60, 2 ** i) * (0.5 + random.random()))
        raise LLMError(f"gave up after {n} attempts: {err}")


class MockClient:
    """Deterministic stand-in used ONLY by tests and the integration check.

    Results produced with it are tagged model='MOCK', written under results/mock, and
    rejected by the analysis stage.
    """

    def __init__(self, mode="ok"):
        self.mode, self.calls = mode, 0
        self.model = {"name": "MOCK"}

    def chat(self, messages):
        import json
        import re
        self.calls += 1
        user = messages[1]["content"]
        ids = re.findall(r"^(h\d+)\|", user, re.M)
        n = sum(f'"{k}"' in messages[0]["content"] for k in "rma")
        if self.mode == "garbage" or (self.mode == "repair" and self.calls % 2 == 1):
            text = "I think the attacker is probably near the servers."
        elif '"ranking"' in messages[0]["content"]:
            text = json.dumps({"ranking": ids[:10]})
        else:
            rows = {h: [(int(h[1:]) * 37 + self.calls) % 60, (int(h[1:]) * 13) % 80, int(h[1:]) % 30][:n] for h in ids}
            text = "```json\n" + json.dumps({"beliefs": rows, **({"acts": 30 + self.calls % 40} if n == 3 or '"acts"' in messages[0]["content"] else {}), "confidence": 60}) + "\n```"
        return dict(text=text, prompt_tokens=len(str(messages)) // 4, completion_tokens=len(text) // 4,
                    latency=0.0, cached=False, attempts=1, finish="stop")
