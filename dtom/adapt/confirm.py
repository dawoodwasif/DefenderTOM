"""Stage 2 (confirmatory). Reads configs/confirm_v3.yaml, which is frozen before the first run (git tag protocol-v3-frozen).

python -m dtom.adapt.confirm tune                  choose the fixed baselines on tuning data -> results/v3/confirm/baselines.json
python -m dtom.adapt.confirm alloc|cage            main environment
python -m dtom.adapt.confirm decept|gte|yt         the matching Python environment, see envs/
Finished cells and episodes are skipped, so an interrupted run continues with the same command.
"""
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dtom" / "ext"))
OUT = ROOT / "results" / "v3" / "confirm"
CFG = yaml.safe_load((ROOT / "configs" / "confirm_v3.yaml").read_text(encoding="utf-8"))
GRID = [round(0.1 * i, 1) for i in range(11)]
CODE = ["configs/confirm_v3.yaml"] + [f"dtom/adapt/{f}.py" for f in ("alloc", "bank", "estimators", "decept", "ext", "cage")]


def fingerprint():
    h = hashlib.sha256()
    for f in CODE:
        h.update(f.encode() + (ROOT / f).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def _pool(n):
    return ProcessPoolExecutor(n)


# ------------------------------------------------------------------ CAN-Alloc
def play(c, spec, s0, n):
    """Mean over both opponent types on the same seed (a 50% population), or the schedule. Returns [types, episodes] of loss, breach, ms and extras."""
    from . import alloc as A
    p = A.params(horizon=c["horizon"], alert_scan=c["scan"], alert_exploit=c["expl"], notice=c["notice"])
    Zs = [np.zeros((n, p.horizon)), np.ones((n, p.horizon))] if c["sched"] == "stationary" else [A.schedule(c["sched"], s0, n, p.horizon)]
    pol = spec if spec in ("heuristic", "none") else dict(phi=spec) if not (isinstance(spec, dict) and "gate" in spec) else spec
    t0 = time.time()
    R = [A.run(pol, s0, n, Z, c["budget"], tuple(c["noise"]), p, beliefs=c["beliefs"], trace=True) for Z in Zs]
    return R, 1000 * (time.time() - t0) / (n * len(R) * -(-p.horizon // p.epoch))


def cell(nm):
    return {**CFG["alloc"]["default"], **CFG["alloc"]["conditions"][nm], "name": nm}


def tune_alloc(a):
    nm, bl = a
    c = dict(cell(nm), beliefs=bl)
    s0, n = CFG["alloc"]["tune"]
    f = OUT / "tune" / f"{nm}_{bl}.json"
    if f.exists():
        return nm, bl, json.loads(f.read_text())
    out = {}
    for k, s in {**{f"phi={x}": x for x in GRID}, **{f"adaptive prior={p}": dict(CFG["estimator"], prior=p) for p in CFG["priors"]}}.items():
        out[k] = [float(r["loss"].mean()) for r in play(c, s, s0, n)[0]]
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out))
    return nm, bl, out


def policies(nm, base):
    b = base["alloc"][nm]
    P = {f"phi={x}": x for x in GRID}
    P.update(adaptive=CFG["estimator"], **CFG["alternatives"], truth="truth", heuristic="heuristic", none="none")
    P["hybrid"] = dict(phi=CFG["estimator"], gate=0.25)
    P.update({f"adaptive prior={p}": dict(CFG["estimator"], prior=p) for p in CFG["priors"]} if cell(nm).get("shift") else {})
    return P, b


def run_alloc(a):
    nm, k, spec, bl, ph = a
    f = OUT / "alloc" / f"{nm}__{bl}__{k}.npz"
    if f.exists() and str(np.load(f)["protocol"]) == ph:
        return nm, k, 0.0
    c = dict(cell(nm), beliefs=bl)
    s0, n = CFG["alloc"]["seeds"]
    t0 = time.time()
    R, ms = play(c, spec, s0, n)
    d = dict(loss=np.stack([r["loss"] for r in R]), breach=np.stack([r["breach"] for r in R]), ms=ms, protocol=ph,
             loss_t=np.stack([r["loss_t"].mean(0) for r in R]), phi_t=np.stack([r["phi_t"].mean(0) for r in R]), z_t=np.stack([r["z_t"].mean(0) for r in R]),
             brier_t=np.stack([((r["phi_t"] - r["z_t"]) ** 2).mean(0) for r in R]), dis_k=np.array([r["dis_k_t"].mean() for r in R]), dis_h=np.array([r["dis_h_t"].mean() for r in R]),
             phi_end=np.stack([r["phi_t"][:, -1] for r in R]).astype(np.float32))
    if c["sched"] == "one" and isinstance(spec, dict):     # aligned to the change, for adaptation delay
        z, x = R[0]["z_t"], R[0]["phi_t"]
        d["align_z"], d["align_phi"], d["align_loss"] = z.astype(np.float32), x.astype(np.float32), R[0]["loss_t"].astype(np.float32)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, **d)
    return nm, k, time.time() - t0


# ------------------------------------------------------------------ other environments
def ext_jobs(env, base):
    c, b, est = CFG[env], base[env], CFG["estimator"]
    P = {"tuned": b["env"], "global": base["global"], "phi=0.5": 0.5, "adaptive": est}
    J = []
    s0, n = c["seeds"]
    if env == "decept":
        for cond, x in c["conditions"].items():
            Q = dict(P, tuned=b["conditions"][cond], truth="truth", **CFG["alternatives"])
            if cond == "native":
                Q.update({f"phi={g}": g for g in GRID})
                Q["truth after 2"] = ("truth", 2)
            J += [dict(env=env, cond=cond, opp=o, policy=k, spec=s[0] if isinstance(s, tuple) else s, delay=s[1] if isinstance(s, tuple) else 0, seed=s0 + i, **x)
                  for i in range(n) for o in c["opponents"] for k, s in Q.items()]
    elif env == "gte":
        Q = dict(P, **CFG["alternatives"], **{"phi=0.0": 0.0, "phi=1.0": 1.0, "k1": "k1"})
        J += [dict(env=env, cond="native", opp="all", policy=k, spec=s, seed=s0 + i) for i in range(n) for k, s in Q.items()]
    elif env == "yt":
        Q = dict(P, **CFG["alternatives"], **{"phi=0.0": 0.0, "phi=1.0": 1.0})
        J += [dict(env=env, cond="native", opp=o, policy=k, spec=s, seed=s0 + i) for o in c["opponents"] for i in range(n if o.endswith("Red_Blue") else c["blue_first"]) for k, s in Q.items()]
    else:
        Q = dict(P, adaptive=dict(est, hazard=c["hazard"]), none="none")
        J += [dict(env=env, cond="native", opp=o, policy=k, spec=s, seed=s0 + i) for i in range(n) for o in c["opponents"] for k, s in Q.items()]
    seen, out = {}, []                           # the same phi under two names is run once and copied in the analysis
    for j in J:
        key = (j["cond"], j["opp"], json.dumps([j["spec"], j.get("delay", 0)]), j["seed"])
        if key in seen:
            seen[key]["alias"].append(j["policy"])
        else:
            seen[key] = j
            j["alias"] = [j["policy"]]
            out.append(j)
    return out


def one(j):
    if j["env"] == "cage":
        from . import cage
        t0 = time.time()
        r = cage.episode(j["opp"], j["spec"], j["seed"])
        return dict(j, r=r, ms=1000 * (time.time() - t0))
    from .explore_ext import one as f
    return f(j)


def main(what, workers=2):
    ph = fingerprint()
    OUT.mkdir(parents=True, exist_ok=True)
    if what == "tune":
        names = list(CFG["alloc"]["conditions"])
        need = sorted({(nm, cell(nm)["beliefs"]) for nm in names} | {(nm, x) for nm in names if cell(nm).get("sources") for x in ("filter", "rules")})
        with _pool(workers) as ex:
            T = {(nm, bl): t for nm, bl, t in ex.map(tune_alloc, need)}
        from .select import select
        base = select(CFG, T, GRID)
        base["protocol"] = ph
        (OUT / "baselines.json").write_text(json.dumps(base, indent=1))
        print(json.dumps(base, indent=1))
        return
    base = json.loads((OUT / "baselines.json").read_text())
    assert base["protocol"] == ph, "the protocol changed after the baselines were chosen"
    t0 = time.time()
    if what == "alloc":
        J = []
        for nm in CFG["alloc"]["conditions"]:
            P, b = policies(nm, base)
            own = cell(nm)["beliefs"]
            J += [(nm, k, s, own, ph) for k, s in P.items()]
            if cell(nm).get("sources"):
                o = "filter" if own == "rules" else "rules"
                J += [(nm, k, s, o, ph) for k, s in P.items() if k.startswith("phi=") or k == "adaptive"]
        with _pool(workers) as ex:
            for i, (nm, k, s) in enumerate(ex.map(run_alloc, J), 1):
                if i % 25 == 0 or i == len(J):
                    print(f"{i}/{len(J)} {nm} {k} {(time.time() - t0) / 60:.1f} min", flush=True)
        return
    f = OUT / f"{what}.jsonl"
    have = set()
    if f.exists():
        for line in open(f, encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r["protocol"] == ph:
                have.add((r["cond"], r["opp"], r["policy"], r["seed"]))
    J = [j for j in ext_jobs(what, base) if (j["cond"], j["opp"], j["policy"], j["seed"]) not in have]
    print(len(have), "done,", len(J), "to run", flush=True)
    with _pool(workers) as ex, open(f, "a", encoding="utf-8", newline="\n") as fh:
        for i, r in enumerate(ex.map(one, J, chunksize=1 if what == "cage" else 20), 1):
            r["r"].pop("rows", None), r["r"].pop("rew", None)
            fh.write(json.dumps(dict(r, protocol=ph), default=float) + "\n")
            if i % 500 == 0 or i == len(J):
                fh.flush()
                print(f"{i}/{len(J)} {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2)
