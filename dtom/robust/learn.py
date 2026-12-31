"""A learned opponent model for CAN-Alloc: no knowledge of the attacker's decision rule.

Trained offline on simulated interaction histories. What is used where:
  at decision time   alerts, decoy hits, own placements, which hosts are critical, the step number. Nothing else.
  as training label  (1) which kind of opponent produced the history, responsive or not (a red team knows which agent it ran);
                     (2) which hosts were attacked in the following epoch. Two versions:
                         "learned"      the simulator's own log of exploit attempts (privileged training supervision)
                         "learnedvis"   only the attempts the defender's sensors showed, reweighted by the sensors' public rates
                     "learnedimp"   like "learned", but the target model is never told the kind of opponent. It has no U1, U2 and no phi:
                                    whatever it learns about the opponent is implicit. The baseline without explicit opponent modelling.
                     "learnedvar"   like "learned", trained on games with randomly drawn sensor rates, alert loss, false alarms, chance of
                                    noticing a decoy and sharpness of target choice. The defender is not told the drawn values.
Two networks share their inputs. Both treat hosts symmetrically (same weights for every host, pooled context):
  target model  q(h | history, z): where the next exploits go if the opponent ignores (z = 0) or acts on (z = 1) suspicion
  kind model    P(Z = 1 | history), trained on balanced classes. The change of its log-odds from epoch to epoch is the
                evidence d handed to the same phi estimators that every other belief source uses.
The policy that generates training histories never uses the published rules either (random and rough-filter placements).
Inference is plain numpy; torch is needed only for training.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models" / "alloc"
DEC = (0.7, 0.9, 0.98)


class Features:
    """Per-host summary of the defender-visible history."""

    def __init__(self, crit):
        E, n = crit.shape
        self.crit, self.t = crit.astype(float), 0
        self.c = np.zeros((E, n, 9))                # scans, exploits, hits at three time constants
        self.dec, self.exp = np.zeros((E, n)), np.zeros((E, n))
        self.nh, self.since, self.after, self.before = np.zeros((E, n)), np.full((E, n), 1e3), np.zeros((E, n)), np.zeros((E, n))
        self.sus, self.w = np.zeros((E, n)), np.zeros((E, n))

    def update(self, scan, expl, hit, dec):
        o = np.stack([scan, expl, hit], -1).astype(float)
        for i, g in enumerate(DEC):
            self.c[..., 3 * i:3 * i + 3] = self.c[..., 3 * i:3 * i + 3] * g + o
        self.t += 1
        a = scan + 2.0 * expl + 2.0 * hit
        self.since += 1
        self.after = self.after * 0.98 + a * (self.nh > 0)          # activity on a host after its first decoy hit
        self.w = self.w * 0.98 + (self.nh > 0)                      # and for how long it could have been seen
        self.before = self.before * 0.98 + a * (self.nh == 0)
        self.nh += hit
        self.since = np.where(hit, 0, self.since)
        self.dec, self.exp = dec.astype(float), self.exp * 0.95 + dec

    def get(self):
        x = np.concatenate([self.c, np.stack([self.crit, self.dec, self.exp / 5, np.minimum(self.nh, 5) / 2, np.where(self.nh > 0, np.exp(-self.since / 5), 0), np.where(self.nh > 0, np.exp(-self.since / 30), 0),
                                              self.after / 3, self.w / 20, self.before / 3, self.after / (self.w + 2)], -1)], -1)
        m, c = x.mean(1, keepdims=True), (x * self.crit[..., None]).sum(1, keepdims=True) / 3
        t = np.full(x.shape[:2] + (1,), min(self.t, 60) / 60)
        return np.concatenate([x, np.broadcast_to(m, x.shape), np.broadcast_to(c, x.shape), t], -1).astype(np.float32)


NF = 19 * 3 + 1


def silu(x):
    return x / (1 + np.exp(-np.clip(x, -60, 60)))


class Net:
    """Per-host network h -> score, or pooled over hosts. Weights from an .npz file."""

    def __init__(self, z, name):
        self.L = []
        i = 0
        while f"{name}.w{i}" in z:
            self.L.append((z[f"{name}.w{i}"].astype(np.float64), z[f"{name}.b{i}"].astype(np.float64)))
            i += 1
        self.mu, self.sd = z["mu"], z["sd"]

    def __call__(self, x, z=None, pool=0):
        x = (x - self.mu) / self.sd
        if z is not None:
            x = np.concatenate([x, np.full(x.shape[:2] + (1,), z)], -1)
        for i, (w, b) in enumerate(self.L):
            x = x @ w.T + b
            if i < len(self.L) - 1:
                x = silu(x)
            if pool and i == pool - 1:
                x = x.mean(1)
        return x[..., 0]


class LearnedSource:
    cache = {}

    def __init__(self, crit, p, name):
        if name not in self.cache:
            z = dict(np.load(MODELS / f"{name}.npz"))
            self.cache[name] = Net(z, "target"), Net(z, "kind"), float(z["temp"])
        self.target, self.kind, self.temp = self.cache[name]
        self.f, self.W, self.l = Features(crit), p.epoch, np.zeros(len(crit))

    def update(self, scan, expl, hit, dec):
        self.f.update(scan, expl, hit, dec)
        if self.f.t % self.W:
            return np.zeros(len(self.l))
        x = self.f.get()
        l = np.clip(self.kind(x, pool=2) * self.temp, -6, 6)
        d, self.l = l - self.l, l
        return d

    def utilities(self, crit):
        x = self.f.get()
        out = []
        imp = self.target.L[0][0].shape[1] == NF
        for z in (0.0, 1.0):
            s = self.target(x, None if imp else z)
            q = np.exp(s - s.max(1, keepdims=True))
            out.append(crit * q / q.sum(1, keepdims=True))
        return tuple(out)


# ------------------------------------------------------------------ training
def histories(s0, E, src, budgets=(1, 2), eps=0.35, **kw):
    """Labelled histories from E episodes per opponent kind and budget."""
    from .game import params, run
    p = params(**kw.pop("prm", {}))
    out = []
    for b in budgets:
        for z in (0, 1):
            f = np.random.default_rng([s0, b, z]).random(E)                  # a different fixed phi in every training episode
            r = run(f, src, s0 + 500000 * z + 1000000 * b, E, np.full((E, p.horizon), float(z)), b, prm=p, behave=dict(eps=eps), record=True, **kw)
            X = r["x"]
            out.append(dict(x=np.stack(X["feat"], 1), true=X["true"], seen=X["seen"], z=np.full(E, z)))
    return join(out)


def join(D):
    """One row per epoch, so that episodes of different length can be mixed."""
    fl = lambda a: a.reshape((-1,) + a.shape[2:])  # noqa: E731
    D = [d if d["x"].ndim == 3 else dict(x=fl(d["x"]), true=fl(d["true"]), seen=fl(d["seen"]), z=np.repeat(d["z"], d["x"].shape[1])) for d in D]
    return {k: np.concatenate([d[k] for d in D]) for k in D[0]}


def fit(tr, va, label="true", width=64, epochs=12, lr=4e-3, seed=0, verbose=False, implicit=False, linear=False):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    mu, sd = tr["x"].mean((0, 1)), tr["x"].std((0, 1)) + 1e-3
    def data(d):
        return torch.tensor((d["x"] - mu) / sd), torch.tensor(d[label], dtype=torch.float32), torch.tensor(d["z"], dtype=torch.float32)
    A, V = data(tr), data(va)
    Vt = torch.tensor(va["true"], dtype=torch.float32)          # models are compared, and stopped, on their own labels; reported on the true ones
    act = nn.SiLU()
    ni = NF if implicit else NF + 1
    target = nn.ModuleList([nn.Linear(ni, 1)] if linear else [nn.Linear(ni, width), nn.Linear(width, width), nn.Linear(width, 1)])
    kind = nn.ModuleList([nn.Linear(NF, width), nn.Linear(width, width), nn.Linear(width, 32), nn.Linear(32, 1)])
    def f_t(x, z):
        if not implicit:
            x = torch.cat([x, z[:, None, None].expand(-1, 8, 1)], -1)
        if linear:
            return target[0](x)[..., 0]
        return target[2](act(target[1](act(target[0](x)))))[..., 0]
    def f_k(x):
        x = act(kind[1](act(kind[0](x)))).mean(1)
        return kind[3](act(kind[2](x)))[..., 0]
    def l_t(d, i):
        return -(d[1][i] * torch.log_softmax(f_t(d[0][i], d[2][i]), 1)).sum() / d[1][i].sum()
    def l_k(d, i):
        return nn.functional.binary_cross_entropy_with_logits(f_k(d[0][i]), d[2][i])
    log = {}
    for nm, net, loss in (("target", target, l_t), ("kind", kind, l_k)):
        opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-3)
        n, bs = len(A[0]), 2048
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * (n // bs + 1))
        best, keep = 1e9, None
        for ep in range(epochs):
            for i in torch.randperm(n).split(bs):
                opt.zero_grad()
                loss(A, i).backward()
                opt.step()
                sch.step()
            with torch.no_grad():
                v = float(loss(V, slice(None)))
            if v < best:
                best, keep = v, {k: x.clone() for k, x in net.state_dict().items()}
            if verbose and ep % 5 == 4:
                print(nm, ep + 1, round(v, 4), flush=True)
        net.load_state_dict(keep)
        log[nm] = best
        if nm == "target":
            with torch.no_grad():
                log[nm] = float(-(Vt * torch.log_softmax(f_t(V[0], V[2]), 1)).sum() / Vt.sum())
    with torch.no_grad():                                        # temperature of the kind model, on the validation block
        s = f_k(V[0])
        g = np.linspace(0.5, 1.5, 41)
        temp = g[int(np.argmin([float(nn.functional.binary_cross_entropy_with_logits(s * float(c), V[2])) for c in g]))]
    w = dict(mu=mu, sd=sd, temp=temp)
    for nm, net in (("target", target), ("kind", kind)):
        for i, m in enumerate(net):
            w[f"{nm}.w{i}"], w[f"{nm}.b{i}"] = m.weight.detach().numpy(), m.bias.detach().numpy()
    return w, log


def save(name, w):
    MODELS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(MODELS / f"{name}.npz", **w)


def note(name, **kw):
    f = MODELS / "training.json"
    d = json.loads(f.read_text()) if f.exists() else {}
    d[name] = kw
    f.write_text(json.dumps(d, indent=1))


def gbt(tr, va, label="true"):
    """Gradient-boosted trees on the same inputs: Poisson counts of exploits per host, and the opponent's kind from pooled inputs."""
    from sklearn.ensemble import HistGradientBoostingClassifier as C, HistGradientBoostingRegressor as R
    def host(d):
        x, zz = d["x"], d["z"][:, None, None]
        return np.concatenate([x, np.broadcast_to(zz, x.shape[:2] + (1,))], -1).reshape(-1, NF + 1)
    m = R(loss="poisson", max_iter=300, learning_rate=0.06, max_leaf_nodes=31, early_stopping=False).fit(host(tr), tr[label].ravel())
    q = m.predict(host(va)).reshape(-1, 8)
    y = va["true"]
    ce_t = -(y * np.log(q / q.sum(1, keepdims=True))).sum() / y.sum()
    def pooled(d):
        x = d["x"]
        c = x[..., 9] > 0
        o = np.argsort(-(x[..., 12] + 1e-3 * x[..., 15]) - 10 * c, 1)[:, :3]                # the critical hosts, most suspected first
        return np.concatenate([np.take_along_axis(x[..., :19], o[..., None], 1).reshape(len(x), -1), x[:, 0, 19:]], 1)
    k = C(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, early_stopping=False).fit(pooled(tr), tr["z"])
    p = np.clip(k.predict_proba(pooled(va))[:, 1], 1e-4, 1 - 1e-4)
    z = va["z"]
    return dict(target=float(ce_t), kind=float(-np.mean(z * np.log(p) + (1 - z) * np.log(1 - p))))


def varied(s0, n, src, configs, seed):
    """Histories from randomly drawn games. The ranges are wide on purpose and were not fitted to any test condition."""
    out = []
    for i in range(configs):
        r = np.random.default_rng([seed, i])
        drop = float(r.choice([0, r.uniform(0.1, 0.7)]))
        prm = dict(notice=float(r.uniform(0.05, 1)), alert_scan=float(r.uniform(0.15, 0.95)), alert_exploit=float(r.uniform(0.35, 0.97)), temperature=float(r.uniform(0.08, 0.5)), horizon=int(r.choice([60, 60, 60, 240])))
        out.append(histories(s0 + 20_000 * i, n, src, prm=prm, noise=(drop, drop / 12)))
    return join(out)


def main_varied():
    import time

    import torch
    torch.set_num_threads(2)
    t0 = time.time()
    tr = join([varied(300_000_000, 60, "filter", 80, 5), varied(310_000_000, 60, "learned", 80, 6)])
    va = join([varied(350_000_000, 40, "filter", 20, 7), varied(360_000_000, 40, "learned", 20, 8)])
    w, log = fit(tr, va)
    save("learnedvar", w)
    note("learnedvar", labels="true", epochs_train=len(tr["z"]), epochs_validation=len(va["z"]), validation_loss=log, temperature=float(w["temp"]))
    print(log, len(tr["z"]), round(time.time() - t0), "s")


def main():
    import time

    import pandas as pd
    import torch
    torch.set_num_threads(2)
    t0 = time.time()
    # round 1: histories under the rough filter. round 2: under the round-1 model, so that training covers the situations its own plans create
    # episodes of 60 and of 240 steps: a model trained on short episodes only lost all skill after step 60 (results/v4/explore/first_version)
    def block(s0, n, src):
        return join([histories(s0, n, src), histories(s0 + 10_000_000, n // 5, src, prm=dict(horizon=240))])
    a, va1 = block(100_000_000, 4000, "filter"), block(150_000_000, 800, "filter")
    w, log = fit(a, va1)
    save("learned0", w)
    b, va2 = block(200_000_000, 4000, "learned0"), block(250_000_000, 800, "learned0")
    tr, va = join([a, b]), join([va1, va2])
    rows = []
    base = va["true"]
    rows.append(dict(model="no model (uniform)", target=float(np.log(8)), kind=float(np.log(2))))
    crit = va["x"][..., 9] > 0
    f = (base * crit).sum() / base.sum()
    rows.append(dict(model="critical hosts more likely (constant)", target=float(-(f * np.log(f / 3) + (1 - f) * np.log((1 - f) / 5))), kind=float(np.log(2))))
    for nm, kw in (("conditional logit", dict(linear=True)), ("neural network", {}), ("neural network, visible labels", dict(label="seen")), ("neural network, no opponent label", dict(implicit=True))):
        w, log = fit(tr, va, **kw)
        rows.append(dict(model=nm, **log))
        if nm.startswith("neural"):
            name = {"neural network": "learned", "neural network, visible labels": "learnedvis", "neural network, no opponent label": "learnedimp"}[nm]
            save(name, w)
            note(name, labels=kw.get("label", "true"), epochs_train=len(tr["z"]), epochs_validation=len(va["z"]), validation_loss=log, temperature=float(w["temp"]), parameters=int(sum(x.size for k, x in w.items() if "." in k)))
        print(nm, log, round(time.time() - t0), "s", flush=True)
    rows.append(dict(model="gradient-boosted trees", **gbt(tr, va)))
    out = ROOT / "results" / "v4" / "explore"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "model_choice.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(), round(time.time() - t0), "s")


if __name__ == "__main__":
    import sys
    main_varied() if sys.argv[1:] == ["varied"] else main()
