"""Protocol v4, CAN-Alloc and DECEPT-RL. Reads configs/confirm_v4.yaml.

python -m dtom.robust.confirm alloc [workers]            E1 and E2: tuning, then the confirmatory cells
python -m dtom.robust.confirm predict [workers]          E3, step 1: pilots and predictions -> results/v4/confirm/predictions.json
python -m dtom.robust.confirm outcomes [workers]         E3, step 2: outcomes. Refuses to run before the predictions are written
python -m dtom.robust.confirm decept | decept-predict | decept-outcomes      the same in the DECEPT-RL environment (envs/)
Finished cells are skipped, so an interrupted run continues with the same command.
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
OUT = ROOT / "results" / "v4" / "confirm"
CFG = yaml.safe_load((ROOT / "configs" / "confirm_v4.yaml").read_text(encoding="utf-8"))
GRID = [round(0.1 * i, 1) for i in range(11)]
CODE = ["configs/confirm_v4.yaml"] + [f"dtom/robust/{f}.py" for f in ("game", "learn", "static", "predict", "decept")] + [f"dtom/adapt/{f}.py" for f in ("alloc", "bank", "estimators", "decept")]
MODELS = ["alloc/learned.npz", "alloc/learnedvis.npz", "alloc/learnedimp.npz", "alloc/learnedvar.npz", "decept/learned_moves.json"]


def fingerprint():
    h = hashlib.sha256()
    for f in CODE:
        h.update(f.encode() + (ROOT / f).read_bytes().replace(b"\r\n", b"\n"))
    for f in MODELS:
        b = (ROOT / "models" / f).read_bytes()
        h.update(f.encode() + (b.replace(b"\r\n", b"\n") if f.endswith("json") else b))
    return h.hexdigest()[:16]


def cell(nm):
    c = CFG["alloc"]
    return {**c["default"], **c["conditions"][nm], "name": nm}


def policies(nm, src):
    if src == "none":
        return {"heuristic": "heuristic", "none": "none"}
    if src == "learnedimp":
        return {"implicit": 0.5}
    P = {f"phi={x}": x for x in GRID}
    P.update(adaptive=CFG["estimator"], truth="truth", bma=dict(kind="bayes", keep=1.0))
    if cell(nm).get("shift") and src in ("rules", "learned"):
        P.update({f"prior={p}": dict(CFG["estimator"], prior=p) for p in CFG["priors"]})
    return P


def one_alloc(a):
    from . import game as G
    nm, src, k, spec, block, ph = a
    f = OUT / block / f"{nm}__{src}__{k}.npz"
    if f.exists() and str(np.load(f)["protocol"]) == ph:
        return a[:3]
    c = cell(nm)
    s0, n = CFG["alloc"]["tune" if block == "tune" else "seeds"]
    believed = G.params(horizon=c["horizon"], **c["prm"])
    p = G.params(horizon=c["horizon"], **{**c["prm"], **c["wrong"]})
    Z = [np.zeros((n, p.horizon)), np.ones((n, p.horizon))] if c["sched"] == "stationary" else [G.schedule(c["sched"], s0, n, p.horizon)]
    t0 = time.time()
    R = [G.run(spec, None if src == "none" else src, s0, n, z, c["budget"], tuple(c["noise"]), p, believed) for z in Z]
    ms = 1000 * (time.time() - t0) / (n * len(R) * p.horizon / p.epoch)
    d = dict(loss=np.stack([r["loss"] for r in R]).astype(np.float32), ms=ms, protocol=ph)
    if src != "none":
        T = [r["trace"] for r in R]
        d.update(phi_end=np.stack([t["phi"][:, -1] for t in T]).astype(np.float32), brier_t=np.stack([((t["phi"] - t["z"]) ** 2).mean(0) for t in T]), dis_k=np.array([t["dis_k"].mean() for t in T]), dis_h=np.array([t["dis_h"].mean() for t in T]))
        u = [np.where(r["x"]["true"].sum(2, keepdims=True) > 0, (1 - w) * r["x"]["U1"] + w * r["x"]["U2"], 0) for w, r in enumerate(R)] if len(R) == 2 else []
        if u:                       # accuracy of the forecast for the known kind: share of critical exploits that fall on the host rated highest (evaluation only)
            d["top1"] = np.array([(np.take_along_axis(r["x"]["true"], x.argmax(2)[..., None], 2).sum() / (r["x"]["true"] * r["x"]["crit"][:, None]).sum()) for x, r in zip(u, R)])
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, **d)
    return a[:3]


def alloc(ex, ph):
    J = []
    for block in ("tune", "alloc"):
        for nm in CFG["alloc"]["conditions"]:
            for src in CFG["alloc"]["sources"] + ["none"]:
                for k, s in policies(nm, src).items():
                    if block == "tune" and not k.startswith(("phi=", "prior=")):
                        continue
                    J.append((nm, src, k, s, block, ph))
    t0 = time.time()
    for i, r in enumerate(ex.map(one_alloc, J), 1):
        if i % 50 == 0 or i == len(J):
            print(f"{i}/{len(J)} {r} {(time.time() - t0) / 60:.1f} min", flush=True)


# ------------------------------------------------------------------ E3
def _pilot(i):
    from . import predict as P
    c = CFG["predict"]
    return P.pilot(P.draw_config(i, c["draw_seed"]), tuple(c["tune"]), tuple(c["pilot"]))


def _outcome(r):
    from . import predict as P
    return dict(id=r["id"], **P.outcome(r, r["fixed"], *CFG["predict"]["seeds"]))


def predict(ex, ph):
    from .predict import classify
    scale = json.loads((ROOT / "models" / "e3_scale.json").read_text())
    rows = []
    for r in ex.map(_pilot, range(CFG["predict"]["configs"])):
        r["predicted"] = scale["alloc"] * r["shadow"]
        r["class"] = classify(r["predicted"], CFG["predict"]["threshold"])
        rows.append(r)
        print(r["id"], r["source"], round(r["predicted"], 3), r["class"], flush=True)
    write("predictions.json", rows, ph)


def outcomes(ex, ph):
    p = json.loads((OUT / "predictions.json").read_text())
    assert p["protocol"] == ph
    rows = []
    for r in ex.map(_outcome, p["rows"]):
        rows.append(r)
        print(r, flush=True)
    write("outcomes.json", rows, ph)


def write(name, rows, ph):
    f = OUT / name
    assert not f.exists(), f"{f} exists; predictions and outcomes are written once"
    OUT.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(dict(protocol=ph, written=time.strftime("%Y-%m-%d %H:%M:%S"), rows=rows), indent=1, default=float))


# ------------------------------------------------------------------ DECEPT-RL
def one_decept(j):
    from . import decept as R
    o, phi, _, _ = R.episode(j["source"], j["opp"], j["spec"], j["seed"], horizon=j.get("horizon", 30), decoy_cost=j["cost"])
    return dict(j, ret=o["ret"], phi=phi[-1])


def run_jsonl(ex, f, J, ph):
    f.parent.mkdir(parents=True, exist_ok=True)
    key = lambda j: (str(j["cond"]), j["source"], j["policy"], j["opp"], j["seed"])  # noqa: E731
    have = set()
    if f.exists():
        for line in open(f, encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r["protocol"] == ph:
                have.add(key(r))
    J, t0 = [j for j in J if key(j) not in have], time.time()
    print(len(have), "done,", len(J), "to run", flush=True)
    with open(f, "a", encoding="utf-8", newline="\n") as fh:
        for i, r in enumerate(ex.map(one_decept, J, chunksize=20), 1):
            fh.write(json.dumps(dict(r, protocol=ph), default=float) + "\n")
            if i % 500 == 0 or i == len(J):
                fh.flush()
                print(f"{i}/{len(J)} {(time.time() - t0) / 60:.1f} min", flush=True)


def read_decept(f, ph):
    import collections
    D = collections.defaultdict(dict)
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        if r["protocol"] == ph:
            D[str(r["cond"]), r["source"], r["policy"], r["opp"]][r["seed"]] = r["ret"]
    return D


def value(D, cond, src, pol, W=None):
    W = W or CFG["decept"]["weights"]
    s = sorted(D[cond, src, pol, "stealthy"])
    return sum(w * np.array([D[cond, src, pol, o][i] for i in s]) for o, w in W.items())


def decept(ex, ph):
    c = CFG["decept"]
    J = [dict(cond=k, cost=x, source=s, opp=o, policy=f"phi={f}", spec=f, seed=c["tune"][0] + i) for k, x in c["conditions"].items() for s in c["sources"] for o in c["weights"] for f in GRID for i in range(c["tune"][1])]
    run_jsonl(ex, OUT / "decept_tune.jsonl", J, ph)
    D = read_decept(OUT / "decept_tune.jsonl", ph)
    J = []
    for k, x in c["conditions"].items():
        for s in c["sources"]:
            best = max(GRID, key=lambda f: value(D, k, s, f"phi={f}").mean())                      # noqa: B023
            P = {f"phi={f}": f for f in sorted({0.0, 0.5, 1.0, best})}
            P.update(adaptive=CFG["estimator"], truth="truth")
            J += [dict(cond=k, cost=x, source=s, opp=o, policy=p, spec=v, seed=c["seeds"][0] + i, tuned=best) for o in c["weights"] for p, v in P.items() for i in range(c["seeds"][1])]
    run_jsonl(ex, OUT / "decept.jsonl", J, ph)


def decept_config(i):
    r = np.random.default_rng([CFG["predict"]["decept"]["draw_seed"], 77, i])
    return dict(id=i, source=str(r.choice(["rules", "learned"])), cost=round(float(r.uniform(0.05, 1.5)), 2), horizon=int(r.choice([10, 20, 30])))


def _decept_shadow(a):
    """Fixed phi plays; the adaptive planner watches. Value of its choice against the played one, by the planner's own model with the pilot opponent's kind."""
    from . import decept as R
    c, fixed, opp, seed = a
    D = R.D
    Env, Cfg, _, _ = R.v2.load()
    env = Env(Cfg(n_nodes=12, horizon=c["horizon"], seed=seed, attacker_policy=opp, decoy_cost=c["cost"]))
    obs, _ = env.reset(seed=seed)
    P = R.Planner if c["source"] == "learned" else D.Planner
    A, S = (P(env.G, env.goal_node, env.cfg, s) for s in (fixed, CFG["estimator"]))
    z, gain, diff, ret, done, n = float(opp == "stealthy"), 0.0, 0, 0.0, False, 0
    while not done:
        a0, a1 = A.act(obs), S.act(obs)
        if a0 != a1:
            q = A.values(z)
            gain += float(q[a1] - q[a0])
            diff += 1
        obs, r, te, tr, _ = env.step(int(a0))
        ret += float(r)
        n += 1
        done = te or tr
    return gain, diff / n, ret


def decept_predict(ex, ph):
    from .predict import classify
    p = CFG["predict"]["decept"]
    scale, W, rows = json.loads((ROOT / "models" / "e3_scale.json").read_text())["decept"], CFG["decept"]["weights"], []
    for i in range(p["configs"]):
        c = decept_config(i)
        J = [dict(cond=i, cost=c["cost"], horizon=c["horizon"], source=c["source"], opp=o, policy=f"phi={f}", spec=f, seed=p["tune"][0] + s) for o in W for f in GRID for s in range(p["tune"][1])]
        L = {}
        for r in ex.map(one_decept, J, chunksize=20):
            L[r["policy"]] = L.get(r["policy"], 0) + W[r["opp"]] * r["ret"] / p["tune"][1]
        fixed = float(max(L, key=L.get)[4:])
        g = {o: np.array(list(ex.map(_decept_shadow, [(c, fixed, o, p["pilot"][0] + s) for s in range(p["pilot"][1])], chunksize=10))).mean(0) for o in W}
        x = sum(W[o] * g[o] for o in W)
        rows.append(dict(c, fixed=fixed, model=x[0] / abs(x[2]), kappa=x[1], predicted=scale * x[0] / abs(x[2])))
        rows[-1]["class"] = classify(rows[-1]["predicted"], CFG["predict"]["threshold"])
        print(rows[-1], flush=True)
    write("decept_predictions.json", rows, ph)


def decept_outcomes(ex, ph):
    p, W, rows = CFG["predict"]["decept"], CFG["decept"]["weights"], []
    q = json.loads((OUT / "decept_predictions.json").read_text())
    assert q["protocol"] == ph
    for c in q["rows"]:
        v = {}
        for nm, s in (("adaptive", CFG["estimator"]), ("fixed", c["fixed"])):
            J = [dict(cond=c["id"], cost=c["cost"], horizon=c["horizon"], source=c["source"], opp=o, policy=nm, spec=s, seed=p["seeds"][0] + i) for o in W for i in range(p["seeds"][1])]
            r = np.array([x["ret"] for x in ex.map(one_decept, J, chunksize=20)]).reshape(len(W), -1)
            v[nm] = np.array(list(W.values())) @ r
        d = v["adaptive"] - v["fixed"]
        rows.append(dict(id=c["id"], adv=d.mean() / abs(v["fixed"].mean()), se=d.std(ddof=1) / len(d) ** 0.5 / abs(v["fixed"].mean()), adaptive=v["adaptive"].mean(), fixed=v["fixed"].mean()))
        print(rows[-1], flush=True)
    write("decept_outcomes.json", rows, ph)


if __name__ == "__main__":
    what, w = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2
    with ProcessPoolExecutor(w) as ex:
        {"alloc": alloc, "predict": predict, "outcomes": outcomes, "decept": decept, "decept-predict": decept_predict, "decept-outcomes": decept_outcomes}[what](ex, fingerprint())
