"""Experiments in the external public environments. Each environment runs in its own Python environment (envs/).

  python scripts/fetch_external.py                     downloads the pinned commits into external/
  python run_external.py --env gte                     GT-Engage           (numpy only)
  python run_external.py --env decept                  DECEPT-RL           (envs/requirements-decept.txt)
  python run_external.py --env yt                      YAWNING TITAN       (envs/requirements-yt.txt)
  python run_external.py --env gte --stage llm         GT-Engage with language models (main environment, .env needed)
  python run_external.py --env gte --stage estimate    calls and tokens of that stage
Finished episodes are skipped, so an interrupted run is continued by the same command.
"""
import argparse
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "dtom" / "ext")]
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
import yaml  # noqa: E402

from dtom.ext.common import done, ext_hash  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs" / "external.yaml").read_text(encoding="utf-8"))
OUT = ROOT / "results" / "v2"
_ctx = {}


def one(j):
    c, t0 = CFG[j["env"]], time.time()
    phi, watch, use = {}, None, None
    m, s, at = j["method"], j["seed"], j["attacker"]
    if j["env"] == "gte" and j["model"] != "none":
        from dtom.ext import gte_llm
        from dtom.runner import load
        from dtom.llm.client import Client
        mc = load("models.yaml")
        if j["model"] == "MOCK":
            cl = gte_llm.Mock("repair")
        else:
            cl = _ctx.setdefault(j["model"], Client(mc["models"][j["model"]], mc["gateway"], ROOT / "results" / "llm_cache.sqlite"))
        r, watch, use = gte_llm.episode(m, s, cl)
    elif j["env"] == "gte":
        from dtom.ext import gte
        r, watch = gte.episode(None if at == "all" else at, "native" if m == "watch" else m, s, CFG["keep"], tuple(c["constant"]), watch=m == "watch")
    elif j["env"] == "decept":
        from dtom.ext import decept
        if m.startswith("ppo") and m not in _ctx:
            import torch
            from stable_baselines3 import PPO
            torch.set_num_threads(1)
            _ctx[m] = PPO.load(ROOT / "models" / "decept" / f"{m}.zip")
        r, phi, _ = decept.episode(at, m, s, CFG["keep"], _ctx)
    else:
        from dtom.ext import yt
        net, order = at.split("_", 1)
        shape, n = net.rstrip("0123456789"), int("".join(x for x in net if x.isdigit()))
        ctx = _ctx.get(at) or yt.setup(shape, n, order)
        _ctx[at] = ctx
        ppo = None
        if m.startswith("ppo"):
            k = at + m
            if k not in _ctx:
                import torch
                from stable_baselines3 import PPO
                torch.set_num_threads(1)
                _ctx[k] = PPO.load(ROOT / "models" / "yt" / f"{at}_{m[4:]}.zip")
            ppo = _ctx[k]
        r, phi = yt.episode(ctx, m, s, CFG["keep"], ppo)
    out = dict(j, result=r, phi=phi, wall=time.time() - t0, protocol=ext_hash(j["env"], j["model"] != "none"))
    if watch is not None:
        out["watch"] = watch
    if use is not None:
        out["llm"] = use
    return out


def jobs(env, stage, limit=None):
    c, out = CFG[env], []
    s0, n = c["seeds"]
    if stage == "llm":
        L = c["llm"]
        for mdl in L["models"]:
            out += [dict(exp="E-watch", env=env, attacker="all", method="watch", model=mdl, seed=s0 + i) for i in range(L["watch"])]
            out += [dict(exp="E-out", env=env, attacker="all", method=m, model=mdl, seed=s0 + i) for m in L["methods"] for i in range(L["seeds"])]
        return out[:limit]
    n = min(n, limit or n)
    out = [dict(exp="E-out", env=env, attacker=a, method=m, model="none", seed=s) for m in c["methods"] for a in c["opponents"] for s in range(s0, s0 + n)]
    if env == "gte":
        out += [dict(exp="E-watch", env=env, attacker="all", method="watch", model="none", seed=s0 + i) for i in range(min(c["watch"], n))]
        # planners and references on the same mixed games as the language-model runs
        out += [dict(exp="E-out", env=env, attacker="all", method=m, model="none", seed=s0 + i) for m in c["methods"] for i in range(min(c["llm"]["seeds"], n))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", choices=["gte", "decept", "yt"], required=True)
    ap.add_argument("--stage", choices=["nonllm", "llm", "estimate", "check"], default="nonllm")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, help="at most this many seeds (or language-model episodes)")
    a = ap.parse_args()
    if a.stage == "estimate":
        c = CFG["gte"]["llm"]
        w, o = c["watch"] * 5, c["seeds"] * (4 * (len(c["methods"]) - 1) + 5)
        print(f"per model at most {w} calls (belief accuracy) + {o} calls (outcome) = {w + o}; about 0.9k input tokens each (direct: 2.6k), {len(c['models'])} model(s)")
        return 0
    if a.stage == "check":
        J = jobs(a.env, "nonllm", 1)
        if a.env == "gte":
            J += [dict(x, model="MOCK") for x in jobs("gte", "llm") if x["seed"] == CFG["gte"]["seeds"][0]]
        for j in J:
            j["seed"] = 700000
            r = one(j)
            print("ok", j["env"], j["attacker"], j["method"], j["model"], {k: round(v, 3) for k, v in r["result"].items()})
        print("check passed (tuning seed, nothing written)")
        return 0
    llm = a.stage == "llm"
    if llm:
        if a.env != "gte":
            sys.exit("language-model runs are defined for GT-Engage only")
        from dtom.llm.client import load_env
        load_env()
        if not os.environ.get("LLM_API_KEY"):
            sys.exit("LLM_API_KEY is not set. Copy .env.example to .env and fill it in.")
    ph = ext_hash(a.env, llm)
    f = OUT / f"ext_{a.env}{'_llm' if llm else ''}.jsonl"
    OUT.mkdir(parents=True, exist_ok=True)
    have = done(f, ph)
    J = [j for j in jobs(a.env, a.stage, a.limit) if (j["exp"], j["attacker"], j["method"], j["model"], j["seed"]) not in have]
    print(f"{len(have)} episodes done, {len(J)} to run, protocol {ph}", flush=True)
    t0, bad = time.time(), 0
    with ProcessPoolExecutor(a.workers) as ex, open(f, "a", encoding="utf-8", newline="\n") as fh:
        fs = [ex.submit(one, j) for j in J]
        for i, x in enumerate(fs, 1):
            try:
                fh.write(json.dumps(x.result(), default=float) + "\n")
                fh.flush()
            except Exception as e:  # noqa: BLE001
                bad += 1
                print("FAILED", J[i - 1], type(e).__name__, e, flush=True)
            if i % 500 == 0 or i == len(J):
                el = (time.time() - t0) / 60
                print(f"{i}/{len(J)}  {el:.1f} min elapsed, about {el / i * (len(J) - i):.0f} min left", flush=True)
    if bad:
        print(f"{bad} episodes failed and were not recorded. Run the same command again.")
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main())
