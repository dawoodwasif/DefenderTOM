"""Recovers the language models' forecasts for ALL hosts from the response cache. Makes no calls and needs no key.

run_llm.py stored them for critical hosts only. This replays the same histories with the cache switched to offline, stores
the full forecasts in results/v4/llm_full/, and stops if anything differs from the stored results.
    python scripts/export_llm_forecasts.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import run_llm as R  # noqa: E402
from dtom.robust.llm import LLMSource  # noqa: E402


def offline(model):
    from dtom.llm.client import Client
    m = yaml.safe_load((ROOT / "configs/models.yaml").read_text(encoding="utf-8"))
    return Client(m["models"][model], m["gateway"], ROOT / "results/llm_cache.sqlite", offline=True)


def export(r, client):
    kept, old = [], LLMSource.utilities
    def grab(self, crit):                      # noqa: E306
        u = old(self, crit)
        kept.append(self.q.copy())
        return u
    LLMSource.utilities, R.client = grab, client
    try:
        n = R.replay_one({k: r[k] for k in ("id", "budget", "z", "seed", "model")})
    finally:
        LLMSource.utilities = old
    if n["src"]["llm"] != r["src"]["llm"] or n["true"] != r["true"]:
        raise SystemExit(f"{R.key(r)}: the replay differs from the stored result")
    q = np.array(kept).round(4)
    return dict({k: r[k] for k in ("id", "budget", "z", "seed", "model")}, U1=q[:, 0].tolist(), U2=q[:, 1].tolist())


def main():
    out = ROOT / "results/v4/llm_full"
    out.mkdir(parents=True, exist_ok=True)
    for m in ("primary", "second", "third"):
        rows = list(R.read(ROOT / f"results/v4/llm/replay_{m}.jsonl").values())
        with open(out / f"forecasts_{m}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for i, r in enumerate(rows, 1):
                f.write(json.dumps(export(r, offline)) + "\n")
                if i % 40 == 0 or i == len(rows):
                    print(m, i, "of", len(rows), flush=True)
    print("done: send the folder results/v4/llm_full")


if __name__ == "__main__":
    main()
