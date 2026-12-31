"""Published reference: KEEP (King, Bowman and Huang, arXiv:2509.16151), 5th in CAGE Challenge 4.

Its authors' code and trained weights run unchanged, under the same attackers and seeds. KEEP controls every
blue action, so it is a reference for a whole defence and not one of the paired allocation methods.
KEEP is GPL-2.0 and is not bundled. See scripts/fetch_external.py.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
KEEP = Path(os.environ.get("KEEP_DIR", ROOT / "external" / "keep"))


def one(a):
    at, seed = a
    from statistics import mean

    from dtom.envs import compat
    compat.install()
    compat.enable_fast_path(True)
    sys.path.insert(0, str(KEEP))
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    from CybORG import CybORG
    from CybORG.Agents import EnterpriseGreenAgent, SleepAgent
    from CybORG.Simulator.Scenarios import EnterpriseScenarioGenerator
    from submission import Submission

    from dtom.envs.attackers import RED
    from dtom.envs.cage import Probe
    cy = CybORG(EnterpriseScenarioGenerator(blue_agent_class=SleepAgent, green_agent_class=EnterpriseGreenAgent,
                                            red_agent_class=RED[at], steps=500), "sim", seed=seed)
    w = Submission.wrap(cy)
    obs, _ = w.reset()
    st = cy.environment_controller.state
    hosts = [h for h in st.hosts if "router" not in h and "contractor" not in h and "internet" not in h]
    p = Probe(cy, hosts)
    n = 0
    for _ in range(499):
        act = {k: ag.get_action(obs[k], w.action_space(k)) for k, ag in Submission.AGENTS.items() if k in w.agents}
        obs, rew, term, trunc, _ = w.step(act)
        p.update(mean(rew.values()))
        n += 1
        if all(term.values()):
            break
    return dict(attacker=at, seed=seed, steps=n, **p.summary())


if __name__ == "__main__":
    first, n = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (200, 60)
    out = ROOT / "results" / "v2" / "keep.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["attacker"], r["seed"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    jobs = [(a, s) for s in range(first, first + n) for a in ("official", "avoider") if (a, s) not in done]
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "2"))) as ex, open(out, "a", encoding="utf-8") as f:
        for r in ex.map(one, jobs):
            f.write(json.dumps(r) + "\n")
            f.flush()
