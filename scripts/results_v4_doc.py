"""Tables of docs/RESULTS_V4.md, filled from result files. Text around them: docs/RESULTS_V4.in.md. python scripts/results_v4_doc.py"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dtom.robust.analysis import AN  # noqa: E402
from dtom.robust.confirm import CFG  # noqa: E402
from dtom.robust.figures import NICE  # noqa: E402

e1, acc, su, e2, dc = (pd.read_csv(AN / f"{x}.csv") for x in ("e1_tests", "e1_accuracy", "e2_summary", "e2_tests", "e1_decept"))
m, s, r = pd.read_csv(AN / "e3_confusion.csv", index_col=0), json.loads((AN / "e3_summary.json").read_text()), pd.read_csv(AN / "e3_predictors.csv")
ci = lambda x: f"{100 * x.adv:+.1f} [{100 * x.adv_lo:.1f}, {100 * x.adv_hi:.1f}]"  # noqa: E731
star = lambda x: "**" if x.p_holm < 0.05 and abs(x.adv) >= x.mpe else ""  # noqa: E731


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, x)) + " |" for x in rows])


def t(c, f):
    x = e1[(e1.condition == c) & (e1.family == f)].iloc[0]
    b = star(x)
    return b + ci(x) + b


C = list(CFG["alloc"]["conditions"])
T = {}
T["LOSS"] = table(["Condition", "Known rule", "Rough filter", "Learned", "Learned, visible labels", "Learned, varied training", "Learned, no phi"],
                  [[NICE[c]] + [f"{acc[(acc.condition == c) & (acc.source == x)].iloc[0].loss_adaptive:.3f}" for x in ("rules", "filter", "learned", "learnedvis", "learnedvar", "learnedimp")] for c in C])
T["ADAPT"] = table(["Condition", "Learned", "Learned, visible labels", "Learned, varied training", "Known rule (descriptive)"], [[NICE[c]] + [t(c, f"{x}: tuned phi") for x in ("learned", "learnedvis", "learnedvar", "rules")] for c in C])
T["VERSUS"] = table(["Condition", "vs known rule", "vs learned without phi", "vs heuristic"], [[NICE[c]] + [t(c, f"learned vs {x}") for x in ("known rule", "learned without phi", "heuristic")] for c in C])
N = {"tuned": "phi tuned at each share", "half": "phi = 0.5", "uniform": "phi tuned for uniform shares", "minimax": "minimax loss phi", "regret": "minimax regret phi", "mixed": "best random mix of phi", "adaptive": "**adaptive**", "adaptive tuned": "adaptive, prior tuned at each share", "adaptive regret": "adaptive, minimax-regret prior", "implicit": "learned model without phi"}
S = ("native-B1", "native-B2", "long-B2", "notice-B2")
for src in ("rules", "learned"):
    T["ROBUST_" + src] = table(["Policy"] + [f"{NICE[c]}: mean / worst regret" for c in S], [[n] + [f"{100 * q.mean_regret:.1f} / {100 * q.worst_regret:.1f}" for c in S for q in [su[(su.condition == c) & (su.source == src) & (su.rule == k)].iloc[0]]] for k, n in N.items()])
T["SHIFT"] = table(["Policy (known rule)"] + [f"{NICE[c]}: matched / all pairs / extra" for c in S], [[N[k]] + [f"{100 * q.matched_regret:.1f} / {100 * q.mean_regret:.1f} / {100 * q.shift_cost:+.1f}" for c in S for q in [su[(su.condition == c) & (su.source == "rules") & (su.rule == k)].iloc[0]]] for k in ("tuned", "adaptive tuned")])
rows = []
for c in S:
    for src in ("rules", "learned"):
        x = [e2[(e2.condition == c) & (e2.source == src) & (e2.family == f) & (e2.against == a)].iloc[0] for f, a in (("expected loss", "regret"), ("worst-case regret", "regret"), ("expected loss", "mixed"), ("worst-case regret", "mixed"))]
        rows.append([NICE[c], {"rules": "known rule", "learned": "learned"}[src]] + [star(y) + ci(y) + star(y) for y in x])
T["ROBUST_TESTS"] = table(["Condition", "Beliefs", "vs minimax regret phi: mean loss, %", "worst regret, points", "vs best random mix: mean loss, %", "worst regret, points"], rows)
T["CONF"] = table(["Predicted \\ measured", "benefit", "negligible", "harm"], [[k] + [int(v) for v in m.loc[k]] for k in m.index])
P = {"predicted": "**shadow value (the diagnostic)**", "model": "the planner's own value, with the opponent's kind known", "promised": "the value the model promises itself", "kappa": "how often the plans differ", "osc": "decision sensitivity", "brier": "error of phi", "late": "share of loss after phi is reliable"}
T["PRED"] = table(["Quantity", "Rank correlation with the measured effect"], [[P[x.predictor], f"{x.spearman:.2f} [{x.lo:.2f}, {x.hi:.2f}]"] for x in r.itertuples()])
D = [(c, x) for c in ("native", "cost 1.0") for x in ("rules: tuned phi", "learned: tuned phi", "learned: phi=0.5", "learned vs known rule")]
T["DECEPT"] = table(["DECEPT-RL", "Comparison of adaptive", "Advantage, %"], [[c, {"rules: tuned phi": "known rule: vs tuned phi", "learned: tuned phi": "learned: vs tuned phi", "learned: phi=0.5": "learned: vs phi = 0.5"}.get(x, x), ci(dc[(dc.condition == c) & (dc.family == x)].iloc[0])] for c, x in D])
if __name__ == "__main__":
    f = ROOT / "docs" / "RESULTS_V4.in.md"
    if f.exists():
        x = f.read_text(encoding="utf-8")
        for k, v in T.items():
            x = x.replace("{{" + k + "}}", v)
        (ROOT / "docs" / "RESULTS_V4.md").write_text(x, encoding="utf-8")
        print("written")
    else:
        for k, v in T.items():
            print("\n##", k, "\n" + v)
