"""LaTeX tables of protocol v3, from result files only. python -m dtom.adapt.tables"""
import pandas as pd

from ..report import tex_table
from .analysis import AN
from .figures import NICE


def pct(r):
    return f"{100 * r.adv:+.1f} [{100 * r.adv_lo:.1f}, {100 * r.adv_hi:.1f}]"


def pv(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def main():
    t = pd.read_csv(AN / "confirm_tests.csv")
    key = ["environment", "condition"]
    P = t[t.family == "Primary"]
    H, K1, K2, TR = (t[t.family == f].drop_duplicates(key).set_index(key) for f in ("Hedge control", "K=1", "K=2", "Truth"))
    rows = []
    for r in P.sort_values(["native", "adv"], ascending=False).itertuples():
        k = (r.environment, r.condition)
        g = lambda T: f"{100 * T.loc[k].adv:+.1f}" if k in T.index else "--"  # noqa: E731,B023
        phi = r.against.split("=")[-1].rstrip(")")
        rows.append([("" if r.native else "$^\\dagger$") + r.environment, NICE.get(r.condition, r.condition), str(r.n), phi, pct(r), pv(r.p_holm), f"{100 * r.mde:.1f}", g(H), g(K1), g(K2), g(TR)])
    (AN / "tab_v3_primary.tex").write_text(tex_table(rows, ["Environment", "Condition", "$n$", "Tuned $\\phi$", "Adaptive vs tuned $\\phi$, \\%", "$p$ (Holm)", "MDE", "vs 0.5", "vs $K$=1", "vs $K$=2", "True $Z$"], "llrrrrrrrrr",
        "Confirmatory tests. Relative advantage of the adaptive method (positive is better) with 95\\% bootstrap interval; the other columns give its advantage over other fixed rules, and the advantage of a planner that is told $Z$ over the tuned $\\phi$. $^\\dagger$ extension, not a native setting.", "tab:v3primary"), encoding="utf-8")
    S = t[t.family == "Shift"]
    rows = [[NICE[r.condition.split(":")[0]], f"{100 * r.qt:.0f}\\%", f"{100 * r.qd:.0f}\\%", r.against.split(" ")[0].replace("phi=", ""), pct(r), pv(r.p_holm)] for r in S.itertuples()]
    (AN / "tab_v3_shift.tex").write_text(tex_table(rows, ["CAN-Alloc", "Tuned for", "Deployed at", "Fixed $\\phi$", "Adaptive vs fixed, \\%", "$p$ (Holm)"], "lrrrrr",
        "Deployment under a different share of responsive opponents than the one used for tuning. The adaptive prior was chosen on the same tuning data as the fixed $\\phi$.", "tab:v3shift"), encoding="utf-8")
    d = pd.read_csv(AN / "exploratory_all.csv")
    d = d[(d.estimator == "switch") & (d.environment == "CAN-Alloc") & d.beliefs.isin(["rules", "filter"])]
    rows = []
    for (b, g), x in d.groupby(["beliefs", "group"]):
        c = x.grade.value_counts()
        rows.append([{"rules": "public rules", "filter": "rough"}[b], g, str(len(x)), f"{100 * x.adv.mean():+.1f}", f"{100 * x.adv.min():+.1f}", f"{100 * x.adv.max():+.1f}", str(c.get("gain", 0) + c.get("substantial gain", 0) + c.get("slight gain", 0)), str(c.get("negligible", 0) + c.get("unclear", 0)),
                     str(c.get("harm", 0) + c.get("slight harm", 0)), f"{x.brier_late.mean():.2f}", f"{100 * x.plan_differs_K1_K2.mean():.0f}\\%"])
    (AN / "tab_v3_explore.tex").write_text(tex_table(rows, ["Beliefs", "Study", "Cells", "Mean, \\%", "Min", "Max", "Better", "Unclear", "Worse", "Late Brier", "Plans differ"], "llrrrrrrrrr",
        "Exploratory sweep: advantage of the switching filter over the fixed $\\phi$ tuned for each cell. Better and worse: 95\\% interval excludes zero, uncorrected.", "tab:v3explore"), encoding="utf-8")
    print("tables written")


if __name__ == "__main__":
    main()
