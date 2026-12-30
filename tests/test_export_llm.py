"""The export of full forecasts survives an overwritten answer and an answer missing from the cache."""
import importlib.util
import json
import zlib
from pathlib import Path

import numpy as np

import run_llm as R
from dtom.llm.client import LLMError

spec = importlib.util.spec_from_file_location("export_llm", Path(R.ROOT) / "scripts/export_llm_forecasts.py")
X = importlib.util.module_from_spec(spec)
spec.loader.exec_module(X)


class ByPrompt:
    """Answers depend on the prompt only, like the cache."""

    def __init__(self, lost=(), changed=()):
        self.lost, self.changed, self.k = lost, changed, -1

    def chat(self, m):
        self.k += 1
        if self.k in self.lost:
            raise LLMError("offline: response is not in the cache")
        n = zlib.crc32(json.dumps(m).encode()) + (self.k in self.changed)
        t = json.dumps(dict(beliefs={f"h{i}": [(i * 7 + n) % 20 + 3, (i * 5 + n) % 20 + 3] for i in range(8)}, acts=30 + n % 40))
        return dict(text=t, prompt_tokens=1, completion_tokens=1, latency=0.0, cached=True)


def test_export(monkeypatch):
    monkeypatch.setattr(R, "client", lambda m: ByPrompt())
    r = R.replay_one(dict(id="A7", budget=2, z=1, seed=80003, model="MOCK"))
    a, b = X.export(r, lambda m: ByPrompt()), X.export(r, lambda m: ByPrompt(lost=(5,), changed=(0,)))
    assert all(a["ok"]) and np.allclose(np.sum(a["U1"], 1), 1, atol=1e-3)
    assert [i for i, k in enumerate(b["ok"]) if not k] == [0, 5]
    assert a["U1"][7] == b["U1"][7]
