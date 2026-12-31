"""Recovers the language models' forecasts for ALL hosts from the response cache. Makes no calls and needs no key.

run_llm.py stored them for critical hosts only. This replays the same histories with the cache switched to offline and
stores the full forecasts in results/v4/llm_full/. Each epoch is compared with the stored critical part. When two games
sent the same prompt at the same moment, the server could give two answers and the cache kept the later one; such epochs
do not match, are marked ok = false, and are left out of the score for every source.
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
from dtom.llm.client import Client, LLMError  # noqa: E402
from dtom.robust.llm import LLMSource  # noqa: E402

ID = ("id", "budget", "z", "seed", "model")


def offline(model):
    m = yaml.safe_load((ROOT / "configs/models.yaml").read_text(encoding="utf-8"))
    return Client(m["models"][model], m["gateway"], ROOT / "results/llm_cache.sqlite", offline=True)


def export(r, client):
    kept, old = [], LLMSource.utilities

    def grab(self, crit):
        try:
            u = old(self, crit)
            kept.append(self.q.copy())
            return u
        except LLMError:                                   # this answer is not in the cache
            if self.q is None:
                self.q = np.full((2, self.p.n), 1 / self.p.n)
            kept.append(np.full((2, self.p.n), np.nan))
            return self.crit[None] * self.q[:1], self.crit[None] * self.q[1:]
    LLMSource.utilities, R.client = grab, client
    try:
        n = R.replay_one({k: r[k] for k in ID})
    finally:
        LLMSource.utilities = old
    if n["true"] != r["true"] or n["dec"] != r["dec"]:
        raise SystemExit(f"{R.key(r)}: the history itself differs from the stored one. Please send this message.")
    q, c = np.array(kept), np.array(r["crit"])
    s = np.stack([r["src"]["llm"]["U1"], r["src"]["llm"]["U2"]], 1)
    ok = [bool(np.isfinite(a).all() and np.abs(a * c - b).max() < 1.01e-4) for a, b in zip(q, s)]
    q = np.where(np.array(ok)[:, None, None], q, 0.0).round(4)
    return dict({k: r[k] for k in ID}, ok=ok, U1=q[:, 0].tolist(), U2=q[:, 1].tolist())


def main():
    if not (ROOT / "results/llm_cache.sqlite").exists():
        raise SystemExit("results/llm_cache.sqlite is not here. Run this in the folder where the experiments ran.")
    out = ROOT / "results/v4/llm_full"
    out.mkdir(parents=True, exist_ok=True)
    tot = good = games = 0
    for m in ("primary", "second", "third"):
        rows = list(R.read(ROOT / f"results/v4/llm/replay_{m}.jsonl").values())
        with open(out / f"forecasts_{m}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for i, r in enumerate(rows, 1):
                e = export(r, offline)
                tot, good, games = tot + len(e["ok"]), good + sum(e["ok"]), games + 1
                f.write(json.dumps(e) + "\n")
                if i % 40 == 0 or i == len(rows):
                    print(m, i, "of", len(rows), flush=True)
    print(f"{games} of 720 games, {good} of {tot} forecasts recovered")
    print("FINISHED: send the folder results/v4/llm_full" if games == 720 and good > 0.9 * tot else "NOT COMPLETE: please send this whole output")


if __name__ == "__main__":
    main()
