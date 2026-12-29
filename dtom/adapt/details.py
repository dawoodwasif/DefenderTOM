"""Numbers quoted in docs/RESULTS_V3.md that are not in the test table: hypotheses H1 to H8 one by one."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .analysis import AN, EXP, load_alloc
from .confirm import cell


def main():
    out = []
    say = lambda *a: (print(*a), out.append(" ".join(str(x) for x in a)))  # noqa: E731
    d = pd.read_csv(AN / "exploratory_all.csv")
    a = d[(d.estimator == "switch") & (d.environment == "CAN-Alloc")]
    for b, g in a[a.budget < 3].groupby("beliefs"):
        say(f"[explore] {b}: {len(g)} cells, mean advantage {100 * g.adv.mean():.2f}%, range {100 * g.adv.min():.1f} to {100 * g.adv.max():.1f}, grades {g.grade.value_counts().to_dict()}")
        if len(g) > 5:
            for x in ("brier", "brier_late", "plan_differs_K1_K2", "plan_differs_half"):
                r = spearmanr(g[x], g.adv)
                say(f"   Spearman advantage ~ {x}: {r.statistic:.2f} (p {r.pvalue:.3f})")
    for e in ("switch", "v2", "bma", "tempered", "hedge", "adaptive"):
        g = d[(d.estimator == e) & (d.beliefs == "rules") & (d.budget < 3) & (d.environment == "CAN-Alloc")]
        say(f"[explore] rules, {e}: mean {100 * g.adv.mean():.2f}%, worst {100 * g.adv.min():.2f}%, changing opponents {100 * g[g.group == 'H2 change'].adv.mean():.2f}%")
    # H6 priors
    for w in ("rules", "filter"):
        raw = pd.read_csv(EXP / f"{w}.csv")
        for c in raw[raw.group.isin(["base", "H3 horizon"])].cell.unique():
            g = raw[raw.cell == c].groupby("policy")[["loss", "phi_brier_late"]].mean()
            if "prior=0.1" in g.index:
                say(f"[explore, H6] {w} {c[:6]}: " + ", ".join(f"prior {p}: adaptive {g.loss[f'prior={p}']:.3f} / fixed {g.loss[f'phi={q}']:.3f}" for p, q in ((0.1, 0.1), (0.25, 0.3), (0.5, 0.5), (0.75, 0.8), (0.9, 0.9))))
    # H3 early and late, confirmatory
    import json
    base = json.loads((AN.parent / "confirm" / "baselines.json").read_text())["alloc"]
    for nm in ("native-B1", "native-B2", "long-B2", "notice-B2"):
        x, f = load_alloc(nm, "adaptive"), load_alloc(nm, base[nm]["condition"])
        A, F, B = x["loss_t"].mean(0), f["loss_t"].mean(0), x["brier_t"].mean(0)
        k = len(A) // 4
        say(f"[confirm, H3] {nm}: advantage by quarter " + ", ".join(f"{100 * (1 - A[i * k:(i + 1) * k].sum() / F[i * k:(i + 1) * k].sum()):.1f}%" for i in range(4)) + "; Brier of phi by quarter " + ", ".join(f"{B[i * k:(i + 1) * k].mean():.3f}" for i in range(4)))
        say(f"   mean phi at the end: Z=0 {x['phi_t'][0][-1]:.2f}, Z=1 {x['phi_t'][1][-1]:.2f}; share on the right side of 0.5: {np.mean([(x['phi_end'][0] < 0.5).mean(), (x['phi_end'][1] > 0.5).mean()]):.2f}")
        s = [[(x["phi_end"][z] > t).mean() for t in np.linspace(0, 1, 201)] for z in (0, 1)]
        say(f"   AUC of the final phi: {-np.trapz(s[1], s[0]):.2f}")
    # H2 adaptation delay
    for e in ("adaptive", "v2", "bma"):
        z = load_alloc("one-change-B2", e)
        Z, P = z["align_z"], z["align_phi"]
        ch = np.array([np.flatnonzero(np.abs(np.diff(r)) > 0)[0] + 1 for r in Z])
        dl = []
        for i in range(len(Z)):
            ok = np.flatnonzero((P[i, ch[i]:] > 0.5) == (Z[i, -1] > 0.5))
            dl.append(ok[0] if len(ok) else np.inf)
        dl = np.array(dl)
        say(f"[confirm, H2] one change, {e}: median delay {np.median(dl):.0f} epochs, never within the episode {np.isinf(dl).mean():.0%}")
    b = pd.read_csv(AN / "exploratory_branches.csv")
    say("[explore, H7] one epoch, plan of the estimator against phi = 0.5, same history (gain in expected breaches x 1000):")
    b[["gain_per_change", "gain_per_epoch"]] *= 1000
    say(b[b.estimator.isin(["bma", "truth", "K=1", "K=2"])].groupby(["beliefs", "estimator", "z"])[["share_plan_changed", "gain_per_change", "gain_per_epoch"]].mean().round(3).to_string())
    m = pd.read_csv(AN / "confirm_mechanism.csv")
    say(m.round(3).to_string())
    (AN / "details.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

__all__ = ["cell"]
