"""Gives every epoch the recorded answer to its prompt. Makes no calls.

Both games of a seed can send the model the identical prompt. The server may answer it twice differently, and the cache keeps
one answer per prompt. export_llm_forecasts.py marks an epoch ok = false if that answer is not the one the game planned with.
Here the prompts are rebuilt, and such an epoch gets the recorded answer to the identical prompt, taken from the other game.
Writes results/v4/llm_full/by_prompt.jsonl: one row per such epoch. Stops if a prompt has no answer or two different ones.
    python scripts/match_identical_prompts.py
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import export_llm_forecasts as X  # noqa: E402
import run_llm as R  # noqa: E402


class Recorder:
    """Notes each prompt; its fixed reply is used for nothing (prompts do not depend on earlier replies)."""

    def __init__(self):
        self.seen = []

    def chat(self, m):
        self.seen.append(hashlib.sha256(json.dumps(m).encode()).hexdigest())
        return dict(text=json.dumps(dict(beliefs={f"h{i}": [12, 12] for i in range(8)}, acts=50)), prompt_tokens=1, completion_tokens=1, latency=0.0, cached=True)


def main():
    out, n = [], 0
    for m in ("primary", "second", "third"):
        F = [json.loads(x) for x in open(ROOT / f"results/v4/llm_full/forecasts_{m}.jsonl", encoding="utf-8")]
        S, P, A = R.read(ROOT / f"results/v4/llm/replay_{m}.jsonl"), {}, {}
        for f in F:
            c = Recorder()
            X.export(S[R.key(f)], lambda _: c)  # noqa: B023
            assert len(c.seen) == len(f["ok"])
            P[R.key(f)] = c.seen
            for e, h in enumerate(c.seen):
                if f["ok"][e] and A.setdefault(h, (f["U1"][e], f["U2"][e])) != (f["U1"][e], f["U2"][e]):
                    raise SystemExit("two different recorded answers to one prompt")
        for f in F:
            n += len(f["ok"])
            out += [dict({k: f[k] for k in X.ID}, epoch=e, U1=A[P[R.key(f)][e]][0], U2=A[P[R.key(f)][e]][1]) for e, k in enumerate(f["ok"]) if not k]
    with open(ROOT / "results/v4/llm_full/by_prompt.jsonl", "w", encoding="utf-8", newline="\n") as g:
        g.writelines(json.dumps(r) + "\n" for r in out)
    print(f"{n} epochs, {n - len(out)} with the answer used in the game, {len(out)} with the recorded answer to the identical prompt")


if __name__ == "__main__":
    main()
