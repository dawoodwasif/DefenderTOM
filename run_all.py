"""One entry point.

  python run_all.py --stage check                 imports, simulator, one mock end-to-end pass
  python run_all.py --stage test                  test suite
  python run_all.py --stage verify                replays shipped episodes and compares them exactly
  python run_all.py --stage connect               gateway check and live model list
  python run_all.py --stage estimate              remaining calls, tokens and time
  python run_all.py --stage nonllm --resume       experiments without a language model (already shipped)
  python run_all.py --stage llm --resume          language-model experiments
  python run_all.py --stage analysis              statistics, figures, LaTeX tables
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
RES = ROOT / "results"


def say(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def stage_run(stage, a):
    from dtom.runner import build_jobs, done_keys, execute
    base = RES / stage
    jobs = build_jobs(stage, a.model, a.exp)
    if a.limit:
        jobs = jobs[: a.limit]
    if not a.resume and base.exists() and done_keys(base):
        sys.exit(f"{base} already holds results. Add --resume to continue, or move that folder away to start over.")
    if stage == "llm":
        from dtom.llm.client import load_env
        load_env()
        if not os.environ.get("LLM_API_KEY"):
            sys.exit("LLM_API_KEY is not set. Copy .env.example to .env and fill it in.")
    failed = execute(jobs, base, a.workers, log=say)
    if failed:
        say(f"{len(failed)} jobs failed. They were not recorded; run the same command again to retry them.")
        (base / "failed.json").write_text(json.dumps(failed, indent=1), encoding="utf-8")
        return 1
    (base / "failed.json").unlink(missing_ok=True)
    say("done")
    return 0


def stage_check(a):
    from dtom.runner import execute
    import shutil
    d = RES / "mock"
    shutil.rmtree(d, ignore_errors=True)
    jobs = []
    for env, at, B in (("alloc", "L2", 1), ("cage", "official", 5)):
        for m in ("heuristic", "filter2", "filterA", "direct", "llm1", "llm2", "llmA", "hybridA"):
            jobs.append(dict(exp="mock", env=env, attacker=at, method=m, model="MOCK", budget=B, noise=[0, 0], response="full", seed=1))
    if execute(jobs, d, min(a.workers, 4), mock="repair", log=say):
        return 1
    n = sum(len(f.read_text(encoding="utf-8").splitlines()) for f in d.glob("*.jsonl"))
    say(f"integration check passed: {n} mock episodes. These are software tests, not results; the analysis stage rejects them.")
    return 0


def stage_verify(a):
    """Same seeds must give the same episodes here as on the machine that made the shipped results."""
    from dtom.runner import run_job
    from dtom.stats import read_results
    recs, _ = read_results([RES / "nonllm"])
    pick, seen = [], set()
    for r in recs:
        k = (r["exp"], r["attacker"], r["method"])
        if r["exp"] in ("A1", "C1", "C1R") and k not in seen and r["method"] in ("random", "heuristic", "filter2"):
            seen.add(k)
            pick.append(r)
    if not pick:
        sys.exit("no shipped results match this version of the code")
    bad = 0
    keys = ("exp", "env", "attacker", "method", "model", "budget", "noise", "response", "seed")
    for r in pick:
        new = run_job({k: r[k] for k in keys})["result"]
        diff = {k: (r["result"][k], new[k]) for k in new if k != "plan_ms" and abs(float(new[k]) - float(r["result"][k])) > 1e-9}
        bad += bool(diff)
        say("ok  " if not diff else "DIFF", r["key"], diff or "")
    if bad:
        say("Episodes differ on this machine, so shipped and new results must not be mixed.")
        say("Move results/nonllm away and run: python run_all.py --stage nonllm")
        return 1
    say(f"all {len(pick)} episodes reproduce exactly; shipped and new results can be combined")
    return 0


def stage_connect(a):
    import requests
    from dtom.llm.client import Client, load_env
    from dtom.runner import load
    load_env()
    mc = load("models.yaml")
    base = os.environ.get("LLM_BASE_URL", mc["gateway"]["base_url"]).rstrip("/")
    key = os.environ.get("LLM_API_KEY")
    if not key:
        sys.exit("LLM_API_KEY is not set. Copy .env.example to .env and fill it in.")
    try:
        r = requests.get(base + "/models", headers={"Authorization": f"Bearer {key}"}, timeout=20)
        ids = [m.get("id") for m in r.json().get("data", [])] if r.ok else []
        say(f"GET /models: HTTP {r.status_code}", ids)
    except requests.RequestException as e:
        sys.exit(f"cannot reach {base} ({type(e).__name__}). Is the VPN connected?")
    rc = 0
    msg = [{"role": "system", "content": "Reply with one JSON object and nothing else."},
           {"role": "user", "content": f'Return {{"beliefs": {{"h0": [12]}}, "confidence": 50}} exactly. Ping {time.time():.0f}'}]
    for name in ([a.model] if a.model else mc["models"]):
        try:
            c = Client(mc["models"][name], mc["gateway"], RES / "llm_cache.sqlite")
            o = c.chat(msg)
            say(f"{name}: {c.payload(msg)['model']} answered in {o['latency']:.1f} s, {o['completion_tokens']} output tokens, text {o['text'][:80]!r}")
        except Exception as e:  # noqa: BLE001
            rc = 1
            say(f"{name}: FAILED {e}")
    return rc


def stage_estimate(a):
    from dtom.runner import build_jobs, done_keys, job_key, load
    P = load("protocol.yaml")
    have = done_keys(RES / "llm") if (RES / "llm").exists() else set()
    size = json.loads((ROOT / "docs/prompt_sizes.json").read_text(encoding="utf-8"))
    g = load("models.yaml")["gateway"]
    tot = {}
    for j in build_jobs("llm", a.model, a.exp):
        if job_key(j) in have:
            continue
        n = -(-(P["cage"]["horizon"] - 1) // P["cage"]["epoch"]) if j["env"] == "cage" else P["alloc"]["params"]["horizon"] // P["alloc"]["params"]["epoch"]
        s = size[j["env"]]["direct" if j["method"] == "direct" else "belief"]
        t = tot.setdefault((j["model"], j["exp"]), [0, 0, 0, 0])
        t[0] += 1
        t[1] += n
        t[2] += n * s["prompt_tokens"]
        t[3] += n * (s["answer_tokens"] + a.reasoning_tokens)
    if not tot:
        say("nothing left to run")
        return 0
    print(f"{'model':9s}{'exp':6s}{'episodes':>9s}{'calls':>8s}{'input tok (M)':>15s}{'output tok (M)':>16s}")
    per = {}
    for (m, e), t in tot.items():
        print(f"{m:9s}{e:6s}{t[0]:9d}{t[1]:8d}{t[2] / 1e6:15.1f}{t[3] / 1e6:16.1f}")
        per[m] = per.get(m, 0) + t[1]
    allc = sum(per.values())
    print(f"\n{allc} calls in total, before cache hits and repairs. Output assumes {a.reasoning_tokens} reasoning tokens per call (--reasoning-tokens).")
    for m, c in per.items():
        by_rate, by_lat = c / g["per_hour"], c * a.latency / 3600 / a.workers
        print(f"{m}: {c} calls, at least {max(by_rate, by_lat):.1f} h ({by_rate:.1f} h by rate limit, {by_lat:.1f} h by latency at {a.latency:.0f} s and {a.workers} workers)")
    return 0


def stage_analysis(a):
    import pandas as pd
    from dtom import report, stats
    out = RES / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    recs, skipped = stats.read_results([RES / "nonllm", RES / "llm"])
    if not recs:
        sys.exit(f"no results match protocol {stats.protocol_hash()} (skipped: {skipped})")
    say(f"{len(recs)} episodes, skipped {skipped}")
    cfg = stats.analysis_config()
    df = stats.frame(recs)
    df.to_csv(out / "episodes.csv", index=False)
    num = [c for c in df.columns if c not in stats.CELL + ["method", "model", "seed"] and pd.api.types.is_numeric_dtype(df[c])]
    df.groupby(stats.CELL + ["method", "model"])[num].mean().join(df.groupby(stats.CELL + ["method", "model"]).size().rename("n")).to_csv(out / "means.csv")
    cmp_ = stats.comparisons(df, cfg)
    cmp_.to_csv(out / "comparisons.csv", index=False)
    bel = stats.beliefs(recs)
    bel.to_csv(out / "beliefs.csv", index=False)
    r = report
    figs = {
        "fig_main_alloc": r.forest(df, "alloc", "A1", "breach", "Breach probability (lower is better)", out, "fig_main_alloc"),
        "fig_main_cage": r.forest(df, "cage", "C1", "reward", "CAGE-4 score (higher is better)", out, "fig_main_cage"),
        "fig_reliability": r.reliability(recs, out, "fig_reliability"),
    }
    g = df[df.env == "alloc"]
    b = g[g.exp.isin(["A1", "A3"]) & (g["drop"] == 0) & g.model.isin(["none", "primary"])]
    r.lines(b, "budget", [1, 2, 3], "breach", ["random", "heuristic", "filter1", "filter2", "filterA", "oracle0"], "Decoy budget B", "Breach probability", out,
            "fig_budget_alloc", [(r.ATT[x], b[b.attacker == x]) for x in ("L1", "L2")])
    n = g[((g.exp == "A5") | (g.exp == "A1")) & g.model.isin(["none", "primary"])]
    r.lines(n, "drop", [0.0, 0.3, 0.6], "breach", ["heuristic", "eu0", "filter1", "filter2", "filterA"], "Share of alerts lost", "Breach probability", out,
            "fig_noise_alloc", [(r.ATT[x], n[n.attacker == x]) for x in ("L1", "L2")])
    c1 = pd.concat([df[df.exp == "C1"], df[df.exp == "C1R"].assign(exp="C1")])
    keep = RES / "v2" / "keep.jsonl"
    if keep.exists():
        k = pd.DataFrame([json.loads(x) for x in keep.read_text(encoding="utf-8").splitlines()])
        rows = []
        for at, h in k.groupby("attacker"):
            m = h.set_index("seed")
            for meth in ("nodecoy", "heuristic", "filterA"):
                y = df[(df.exp == "C1") & (df.attacker == at) & (df.method == meth)].set_index("seed").reward
                e = (m.reward - y).dropna()
                if len(e) > 5:
                    lo, hi = stats.boot_ci(e)
                    rows.append(dict(attacker=at, other=meth, n=len(e), keep=m.reward.loc[e.index].mean(), other_mean=y.loc[e.index].mean(), diff=e.mean(), lo=lo, hi=hi))
        pd.DataFrame(rows).to_csv(out / "keep_reference.csv", index=False)
    tabs = {
        "tab_main_alloc": r.main_table(df, "alloc", "A1", [("breach", 3), ("crit_covered", 2)], "CAN-Alloc, budget 1. Mean $\\pm$ 95\\% half-width.", "tab:alloc"),
        "tab_main_cage": r.main_table(c1[c1.attacker != "repaired"], "cage", "C1", [("reward", 1), ("op_root", 2), ("decoy_hits", 1)],
                                      "CAGE-4, budget 5 decoys per 25 steps, shared response playbook. OT root: share of episodes with root on an operational server.", "tab:cage"),
        "tab_tests_llm": r.comparison_table(cmp_, ["Adaptive-LLM", "Baselines-LLM", "Depth-LLM"], "Pre-specified comparisons, language-model methods (paired by seed).", "tab:llm"),
        "tab_tests_nonllm": r.comparison_table(cmp_[cmp_.exp.isin(["A1", "C1", "C1R"])], ["Adaptive-Bayes", "Baselines", "Depth-Bayes", "Headroom"], "Pre-specified comparisons without a language model (paired by seed).", "tab:nonllm"),
        "tab_beliefs": r.belief_table(bel[bel.exp.isin(["C4", "C4L", "A1"])], "Belief accuracy. Skill is relative to the best constant forecast.", "tab:beliefs"),
    }
    for k, t in tabs.items():
        if t:
            (out / f"{k}.tex").write_text(t, encoding="utf-8")
    from dtom.ext import analysis as ext
    ext.run(recs, out, say, df)
    use = df[df.llm_calls > 0]
    if len(use):
        u = use.groupby(["exp", "method", "model"])[[x for x in use.columns if x.startswith("llm_")]].sum()
        u["latency_per_call"] = u.llm_latency / u.llm_calls
        u.to_csv(out / "llm_usage.csv")
    else:
        say("No language-model results yet: their rows, figures and tests are left out, not filled in.")
    say("written to", out, "| figures skipped:", [k for k, v in figs.items() if not v], "| tables skipped:", [k for k, t in tabs.items() if not t])
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=["check", "test", "verify", "connect", "estimate", "nonllm", "llm", "analysis"])
    ap.add_argument("--resume", action="store_true", help="skip finished episodes")
    ap.add_argument("--workers", type=int, default=None, help="parallel episodes (default: 8 for llm, CPU count otherwise)")
    ap.add_argument("--model", choices=["primary", "second", "third"])
    ap.add_argument("--exp", nargs="*", help="experiment ids, for example A1 C1")
    ap.add_argument("--limit", type=int, help="run only the first N jobs")
    ap.add_argument("--reasoning-tokens", type=int, default=1500)
    ap.add_argument("--latency", type=float, default=25.0)
    a = ap.parse_args()
    if a.workers is None:
        a.workers = 8 if a.stage in ("llm", "estimate") else max(1, min(16, os.cpu_count() or 2))
    if a.stage == "test":
        sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")], cwd=ROOT))
    if a.stage in ("nonllm", "llm"):
        sys.exit(stage_run(a.stage, a))
    sys.exit({"check": stage_check, "verify": stage_verify, "connect": stage_connect, "estimate": stage_estimate, "analysis": stage_analysis}[a.stage](a))
