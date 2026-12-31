"""Language-model evaluation of protocol v4 (docs/LLM_EVALUATION.md). CAN-Alloc only; GT-Engage keeps its own command:
   python run_external.py --env gte --stage llm

  python run_llm.py estimate [--latency 20]                 calls, tokens, hours. No network
  python run_llm.py check                                   whole pipeline with a stand-in model. Software test, no network
  python run_llm.py replay --model primary --workers 8      step 1: forecasts on fixed histories
  python run_llm.py select --model primary                  step 2: picks fixed phi and phi reading from the tuning histories. No calls
  python run_llm.py play --model primary --workers 8        step 3: closed loop with the settings of step 2
  python run_llm.py report                                  tables and tests from whatever is finished
Finished episodes are never repeated: stop with Ctrl+C and give the same command again.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import yaml  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs" / "llm_v4.yaml").read_text(encoding="utf-8"))
GRID = [round(0.1 * i, 1) for i in range(11)]
SW = dict(kind="switch", prior=0.5, hazard=0.02)
LOCAL = ("filter", "rules", "learned")
FILES = ["configs/llm_v4.yaml", "configs/confirm_v4.yaml", "dtom/robust/llm.py", "dtom/robust/game.py", "dtom/llm/prompts.py", "dtom/llm/schema.py", "dtom/adapt/alloc.py", "dtom/adapt/estimators.py"]


def fingerprint():
    h = hashlib.sha256()
    for f in FILES:
        h.update(f.encode() + (ROOT / f).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def client(model):
    from dtom.robust.llm import Mock
    if model == "MOCK":
        return Mock()
    from dtom.llm.client import Client
    m = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text(encoding="utf-8"))
    return Client(m["models"][model], m["gateway"], ROOT / "results" / "llm_cache.sqlite")


def usage(S):
    return dict(S.use)


def topk(u, k):
    from dtom.adapt.alloc import topk as f
    return f(np.asarray(u)[None], k)[0]


# ------------------------------------------------------------------ step 1
def replay_one(j):
    """The reference policy (rough filter, phi = 0.5) plays; every belief source then reads the same history."""
    from dtom.adapt import estimators as est
    from dtom.robust import game as G
    from dtom.robust.llm import LLMSource
    p, B, seed = G.params(), j["budget"], j["seed"]
    R = G.run(0.5, "filter", seed, 1, np.full((1, p.horizon), float(j["z"])), B, record=True)
    x, crit = R["x"], R["x"]["crit"]
    holder = {}
    def make(c, prm, s0, noise):
        holder["s"] = LLMSource(c, prm, noise, client(j["model"]), B)
        return holder["s"]
    out = {}
    for nm in ("llm",) + LOCAL:
        S = G.source(make if nm == "llm" else nm, crit, p, seed, (0.0, 0.0))
        e, U1, U2, ph, st = est.make(SW, 1), [], [], [], []
        for t in range(p.horizon):
            if t:
                o = x["obs"][:, t - 1]
                e.step(S.update(o[..., 0], o[..., 1], o[..., 2], x["dec"][:, (t - 1) // p.epoch]))
            if t % p.epoch == 0:
                a, b = S.utilities(np.ones_like(crit))
                U1.append(a[0].round(4).tolist()), U2.append(b[0].round(4).tolist()), ph.append(round(float(e.phi[0]), 4))
                if nm == "llm":
                    st.append(round(float(S.stated.phi[0]), 4))
        out[nm] = dict(U1=U1, U2=U2, evidence=ph, **({"stated": st} if st else {}))
    return dict(j, src=out, dec=x["dec"][0].astype(int).tolist(), true=x["true"][0].tolist(), seen=x["seen"][0].round(3).tolist(), crit=crit[0].astype(int).tolist(), use=usage(holder["s"]))


def play_one(j):
    from dtom.robust import game as G
    from dtom.robust.llm import DirectSource, LLMSource
    h = {}
    def make(c, prm, s0, noise):
        h["s"] = (DirectSource if j["policy"] == "direct" else LLMSource)(c, prm, noise, client(j["model"]), j["budget"])
        return h["s"]
    p = G.params()
    R = G.run(j["spec"], make, j["seed"], 1, np.full((1, p.horizon), float(j["z"])), j["budget"])
    return dict(j, loss=float(R["loss"][0]), phi=R["trace"]["phi"][0].round(4).tolist(), use=usage(h["s"]))


# ------------------------------------------------------------------ jobs
def jobs(step, model, sel=None):
    c, J = CFG[step], []
    if step == "replay":
        for bl in c["blocks"]:
            if model in bl["models"] or model == "MOCK":
                J += [dict(id=bl["id"], budget=bl["budget"], z=z, seed=s, model=model) for s in range(c["seeds"][0], c["seeds"][0] + bl["n"]) for z in (0, 1)]
    else:
        for bl in c["blocks"]:
            s0 = sel[str(bl["budget"])]
            P = dict(adaptive=SW if s0["reading"] == "evidence" else dict(kind="stated"), tuned=s0["phi"], direct=0.5)
            P["phi=0.5"], P["phi=0.0"], P["phi=1.0"] = 0.5, 0.0, 1.0
            J += [dict(id=bl["id"], budget=bl["budget"], z=z, seed=s, model=model, policy=m, spec=P[m]) for s in range(c["seeds"][0], c["seeds"][0] + bl["n"]) for z in (0, 1) for m in bl["methods"]]
    return J


def key(j):
    return "|".join(str(j.get(k)) for k in ("id", "budget", "z", "seed", "model", "policy"))


def read(f):
    rows, ph = {}, fingerprint()
    if f.exists():
        for line in open(f, encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r["protocol"] == ph:
                rows[key(r)] = r
    return rows


def where(step, model, base):
    return base / f"{step}_{model}.jsonl"


def execute(step, model, workers, base, limit=None, sel=None):
    f, fn, ph = where(step, model, base), dict(replay=replay_one, play=play_one)[step], fingerprint()
    have = read(f)
    J = [j for j in jobs(step, model, sel) if key(j) not in have][:limit]
    print(f"{step} {model}: {len(have)} episodes done, {len(J)} to run, protocol {ph}", flush=True)
    base.mkdir(parents=True, exist_ok=True)
    t0, bad, n = time.time(), 0, 0
    with ProcessPoolExecutor(workers) as ex, open(f, "a", encoding="utf-8", newline="\n") as fh:
        fut = {ex.submit(fn, j): j for j in J}
        for x in as_completed(fut):
            n += 1
            try:
                fh.write(json.dumps(dict(x.result(), protocol=ph)) + "\n")
                fh.flush()
            except Exception as e:  # noqa: BLE001
                bad += 1
                print("FAILED", key(fut[x]), f"{type(e).__name__}: {e}"[:200], flush=True)
                if "LLM_API_KEY" in str(e) or bad > 20 and bad == n:
                    for y in fut:
                        y.cancel()
                    sys.exit("Stopped: the gateway cannot be used. Check the key, the VPN and `python run_all.py --stage connect`.")
            if n % 10 == 0 or n == len(J):
                el = (time.time() - t0) / 60
                print(f"{n}/{len(J)}  {el:.0f} min elapsed, about {el / n * (len(J) - n):.0f} min left", flush=True)
    if bad:
        print(f"{bad} episodes failed and were not recorded. Give the same command again.")
    return bad


# ------------------------------------------------------------------ scoring on fixed histories
def shadow(r, src, phi):
    """Weighted observed attempts on critical hosts left open by the plan that `src` with `phi` would have chosen. Lower is better.

    phi: number, "evidence" or "stated". Attempts are the simulator's own log here (evaluation only)."""
    s, B, crit, tot = r["src"][src], r["budget"], np.array(r["crit"]), 0.0
    for k in range(len(r["true"])):
        f = phi if not isinstance(phi, str) else s[phi][k]
        u = crit * ((1 - f) * np.array(s["U1"][k]) + f * np.array(s["U2"][k]))
        y = crit * np.array(r["true"][k])
        tot += (y * (1 - 0.9 * topk(u, B))).sum() * 0.1
    return tot


def split(rows, tuning):
    s0, nt = CFG["replay"]["seeds"][0], CFG["replay"]["tuning"]
    return [r for r in rows if (r["seed"] < s0 + nt) == tuning]


def select(model, base):
    rows, out = list(read(where("replay", model, base)).values()), {}
    for B in sorted({r["budget"] for r in rows}):
        T = [r for r in split(rows, True) if r["budget"] == B]
        L = {f: float(np.mean([shadow(r, "llm", f) for r in T])) for f in GRID}
        br = {x: float(np.mean([np.mean((np.array(r["src"]["llm"][x]) - r["z"]) ** 2) for r in T])) for x in ("stated", "evidence")}
        out[str(B)] = dict(phi=min(L, key=L.get), reading=min(br, key=br.get), tuning_loss=L, tuning_brier=br, histories=len(T))
    f = base / f"select_{model}.json"
    if f.exists() and json.loads(f.read_text())["protocol"] == fingerprint():
        print("already selected, kept:", f)
        return json.loads(f.read_text())["choice"]
    f.write_text(json.dumps(dict(protocol=fingerprint(), choice=out), indent=1))
    print(json.dumps(out, indent=1))
    return out


# ------------------------------------------------------------------ report
def ci(d):
    from dtom.stats import boot_ci
    d = np.asarray(d, float)
    lo, hi = boot_ci(d, 10000)
    sd = d.std(ddof=1)
    from scipy.stats import ttest_1samp
    return dict(n=len(d), diff=d.mean(), lo=lo, hi=hi, p=1.0 if sd == 0 else float(ttest_1samp(d, 0).pvalue), mde=2.8 * sd / len(d) ** 0.5)


def by_seed(rows, f):
    """Mean over both opponent kinds of the same seed."""
    d = {}
    for r in rows:
        d.setdefault(r["seed"], {})[r["z"]] = f(r)
    return {s: (v[0] + v[1]) / 2 for s, v in d.items() if len(v) == 2}


def logloss(r, src):
    s = r["src"][src]
    q, y = np.array(s["U2" if r["z"] else "U1"]), np.array(r["true"])
    q = np.clip(q, 1e-4, None)
    q = q / q.sum(1, keepdims=True)
    return float(-(y * np.log(q)).sum() / y.sum())


def report(base):
    import pandas as pd
    from dtom.stats import holm
    from dtom.robust import game as G
    acc, tests = [], []
    for f in sorted(base.glob("replay_*.jsonl")):
        m = f.stem[7:]
        if m == "MOCK" and "mock" not in str(base):
            continue
        rows, sf = split(list(read(f).values()), False), base / f"select_{m}.json"
        sel = json.loads(sf.read_text())["choice"] if sf.exists() else {}
        for B in sorted({r["budget"] for r in rows}):
            X = [r for r in rows if r["budget"] == B]
            V, c = {}, sel.get(str(B))
            for s in ("llm",) + LOCAL:
                V[s] = by_seed(X, lambda r: logloss(r, s))                                             # noqa: B023
                rd = c["reading"] if s == "llm" and c else "evidence"
                ph = by_seed(X, lambda r: float(np.mean((np.array(r["src"][s][rd]) - r["z"]) ** 2)))    # noqa: B023
                end = [np.array([r["src"][s][rd][-1] for r in X if r["z"] == z]) for z in (0, 1)]
                acc.append(dict(model=m, budget=B, source=s, forecast_log_loss=np.mean(list(V[s].values())), phi_brier=np.mean(list(ph.values())), phi_auc=((end[1][:, None] > end[0]) + 0.5 * (end[1][:, None] == end[0])).mean(),
                                loss_adaptive=np.mean(list(by_seed(X, lambda r: shadow(r, s, rd)).values())), **{f"loss_phi={x}": np.mean(list(by_seed(X, lambda r: shadow(r, s, x)).values())) for x in (0.0, 0.5, 1.0)}))   # noqa: B023
            def add(q, name, a, b):
                k = sorted(set(a) & set(b))
                if len(k) > 5:
                    tests.append(dict(question=q, setting="fixed histories", model=m, budget=B, comparison=name, **ci([b[i] - a[i] for i in k]), relative=np.mean([b[i] - a[i] for i in k]) / abs(np.mean([b[i] for i in k]))))   # noqa: B023
            add("1 forecast", "LLM vs rough filter (log loss)", V["llm"], V["filter"])
            add("4 vs learned model", "LLM vs learned model (log loss)", V["llm"], V["learned"])
            if c:
                S = lambda s, p: by_seed(X, lambda r: shadow(r, s, p))  # noqa: E731,B023
                a = S("llm", c["reading"])
                add("2 adaptive vs fixed", f"LLM adaptive vs LLM fixed phi={c['phi']}", a, S("llm", c["phi"]))
                add("2 adaptive vs fixed", "LLM adaptive vs LLM phi=0.5", a, S("llm", 0.5))
                add("3 defence", "LLM adaptive vs rough filter adaptive", a, S("filter", "evidence"))
                add("4 vs learned model", "LLM adaptive vs learned model adaptive", a, S("learned", "evidence"))
        P = list(read(where("play", m, base)).values())
        for B in sorted({r["budget"] for r in P}):
            X = [r for r in P if r["budget"] == B]
            L = {k: by_seed([r for r in X if r["policy"] == k], lambda r: r["loss"]) for k in {r["policy"] for r in X}}
            s0, n = CFG["play"]["seeds"][0], max(len(v) for v in L.values())
            for s in LOCAL:                                   # the same seeds with the classical and learned sources, computed here
                r = [G.run(SW, s, s0, n, np.full((n, 60), float(z)), B)["loss"] for z in (0, 1)]
                L[f"{s} adaptive"] = {s0 + i: (r[0][i] + r[1][i]) / 2 for i in range(n)}
            r = [G.run("heuristic", None, s0, n, np.full((n, 60), float(z)), B)["loss"] for z in (0, 1)]
            L["heuristic"] = {s0 + i: (r[0][i] + r[1][i]) / 2 for i in range(n)}
            for b, q in (("tuned", "2 adaptive vs fixed"), ("phi=0.5", "2 adaptive vs fixed"), ("direct", "3 defence"), ("filter adaptive", "3 defence"), ("heuristic", "3 defence"), ("learned adaptive", "4 vs learned model")):
                if b in L and "adaptive" in L:
                    k = sorted(set(L["adaptive"]) & set(L[b]))
                    if len(k) > 5:
                        d = [L[b][i] - L["adaptive"][i] for i in k]
                        tests.append(dict(question=q, setting="closed loop", model=m, budget=B, comparison=f"LLM adaptive vs {b}", **ci(d), relative=np.mean(d) / np.mean([L[b][i] for i in k])))
    if not acc:
        print("no language-model results yet")
        return 0
    a, t = pd.DataFrame(acc), pd.DataFrame(tests)
    base.mkdir(parents=True, exist_ok=True)
    a.to_csv(base / "accuracy.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 60)
    print(a.round(3).to_string(index=False))
    if len(t):
        t["p_holm"] = holm(t.p.to_numpy())
        t.to_csv(base / "tests.csv", index=False)
        print("\npositive difference = the language model's side is better (lower loss)\n" + t.round(3).to_string(index=False))
    return 0


def estimate(latency, workers, reasoning):
    g = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text(encoding="utf-8"))["gateway"]
    tot, ex = 0, yaml.safe_load((ROOT / "configs" / "external.yaml").read_text(encoding="utf-8"))["gte"]["llm"]
    print(f"{'model':9}{'step':10}{'calls':>7}{'input M':>9}{'output M':>10}{'hours':>7}")
    for m in ("primary", "second", "third"):
        S = []
        for st in ("replay", "play"):
            if st == "play" and m != "primary":
                continue
            n = len(jobs(st, m, {str(b): dict(phi=0.5, reading="evidence") for b in (1, 2)}))
            # the first epoch has the same prompt for both opponent kinds and all policies, so the cache answers most of those
            S.append((st, n * 12 - (n - len({(j["seed"], j["budget"], j.get("policy") == "direct") for j in jobs(st, m, {str(b): dict(phi=0.5, reading="evidence") for b in (1, 2)})})), 1.05, 0.15))
        if m == "primary":
            S.append(("GT-Engage", ex["watch"] * 5 + ex["seeds"] * (4 * (len(ex["methods"]) - 1) + 5), 1.2, 0.06))
        c = 0
        for st, n, i, o in S:
            h = max(n / g["per_hour"], n * latency / workers / 3600)
            print(f"{m:9}{st:10}{n:7}{n * i / 1000:9.1f}{n * (o + reasoning / 1000) / 1000:10.1f}{h:7.1f}")
            c += n
        print(f"{m:9}{'total':10}{c:7}{'':19}{max(c / g['per_hour'], c * latency / workers / 3600):7.1f}")
        tot += c
    print(f"{tot} calls in all. The three models run at the same time. Assumes {latency:.0f} s per call, {workers} workers, {reasoning} reasoning tokens per call, {g['per_hour']} calls per hour and model.")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["estimate", "check", "replay", "select", "play", "report"])
    ap.add_argument("--model", default="primary", choices=["primary", "second", "third"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--latency", type=float, default=20)
    ap.add_argument("--reasoning-tokens", type=int, default=1500)
    a = ap.parse_args()
    base = ROOT / "results" / "v4" / "llm"
    if a.step == "estimate":
        return estimate(a.latency, a.workers, a.reasoning_tokens)
    if a.step == "report":
        return report(base)
    if a.step == "check":
        import shutil
        base = ROOT / "results" / "mock" / "v4_llm"
        shutil.rmtree(base, ignore_errors=True)
        CFG["replay"]["tuning"] = 6
        for st in ("replay", "play"):
            for b in CFG[st]["blocks"]:
                b["n"] = 14 if st == "replay" else 8
        execute("replay", "MOCK", 2, base)
        sel = select("MOCK", base)
        execute("play", "MOCK", 2, base, sel=sel)
        report(base)
        print("\nCheck passed. These numbers come from a stand-in and mean nothing; they are kept apart in results/mock.")
        return 0
    from dtom.llm.client import load_env
    load_env()
    if a.step == "select":
        need, have = [j for j in jobs("replay", a.model)], read(where("replay", a.model, base))
        nt = CFG["replay"]["seeds"][0] + CFG["replay"]["tuning"]
        miss = [j for j in need if j["seed"] < nt and key(j) not in have]
        if miss:
            sys.exit(f"{len(miss)} tuning histories are missing. Finish `python run_llm.py replay --model {a.model}` first.")
        select(a.model, base)
        return 0
    if not os.environ.get("LLM_API_KEY"):
        sys.exit("LLM_API_KEY is not set. Copy .env.example to .env and fill it in.")
    sel = None
    if a.step == "play":
        f = base / f"select_{a.model}.json"
        if not f.exists() or json.loads(f.read_text())["protocol"] != fingerprint():
            sys.exit(f"Run `python run_llm.py select --model {a.model}` first.")
        sel = json.loads(f.read_text())["choice"]
    return int(execute(a.step, a.model, a.workers, base, a.limit, sel) > 0)


if __name__ == "__main__":
    sys.exit(main())
