"""Validate the CAGE-4 / CybORG integration BEFORE trusting any CAGE-4 number.

Run this on the machine that has CybORG installed, from the repo root:

    python scripts/validate_cage4.py

It does NOT depend on the project wrapper for the first phase: it probes what
your installed CybORG actually exposes, then runs sanity checks that must pass
for CAGE-4 results to be meaningful. Phase 2 then exercises the project's
CAGE4Env adapter end-to-end.

Nothing here proves DefenderToM is good on CAGE-4. It only proves the
environment plumbing is correct. If any CHECK fails, CAGE-4 numbers are not
trustworthy and must be left out of the paper until it passes.
"""
import sys
import os
import traceback

import numpy as np

# Make the project importable when run as `python scripts/validate_cage4.py`.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PASS, FAIL = "PASS", "FAIL"
results = []


def _is_done(term, trunc) -> bool:
    """Robust episode-end detection for PettingZoo/MAE dict or scalar flags."""
    def truthy(x):
        if isinstance(x, dict):
            # '__all__' is the PettingZoo convention; otherwise any agent done.
            if "__all__" in x:
                return bool(x["__all__"])
            return any(bool(v) for v in x.values())
        return bool(x)
    return truthy(term) or truthy(trunc)


def check(name, fn):
    try:
        msg = fn()
        results.append((PASS, name, msg or ""))
        print(f"[{PASS}] {name}  {msg or ''}")
        return True
    except Exception as e:
        results.append((FAIL, name, repr(e)))
        print(f"[{FAIL}] {name}  {e!r}")
        traceback.print_exc()
        return False


# --------------------------------------------------------------------------
# Phase 0: environment & imports
# --------------------------------------------------------------------------
def _imports():
    import CybORG
    info = f"CybORG at {CybORG.__file__}"
    from CybORG import CybORG as _C  # noqa
    return info


def _scenario():
    from CybORG import CybORG
    from CybORG.Simulator.Scenarios import EnterpriseScenarioGenerator
    from CybORG.Agents import SleepAgent, EnterpriseGreenAgent, FiniteStateRedAgent
    sg = EnterpriseScenarioGenerator(
        blue_agent_class=SleepAgent,
        green_agent_class=EnterpriseGreenAgent,
        red_agent_class=FiniteStateRedAgent,
        steps=100,
    )
    cyborg = CybORG(scenario_generator=sg, seed=0)
    globals()["_RAW_CYBORG"] = cyborg
    return "raw CybORG constructed"


def _wrap():
    """CAGE-4 integer/flat interface requires a wrapper. Try the canonical ones."""
    cyborg = globals()["_RAW_CYBORG"]
    wrapped = None
    tried = []
    for modpath, cls in [
        ("CybORG.Agents.Wrappers.EnterpriseMAE", "EnterpriseMAE"),
        ("CybORG.Agents.Wrappers", "BlueFlatWrapper"),
        ("CybORG.Agents.Wrappers.BlueFlatWrapper", "BlueFlatWrapper"),
    ]:
        try:
            mod = __import__(modpath, fromlist=[cls])
            wrapped = getattr(mod, cls)(env=cyborg)
            globals()["_ENV"] = wrapped
            return f"wrapped with {cls}"
        except Exception as e:
            tried.append(f"{cls}: {e!r}")
    raise RuntimeError("no usable wrapper found; tried:\n  " + "\n  ".join(tried))


# --------------------------------------------------------------------------
# Phase 1: contract probing (wrapper-agnostic)
# --------------------------------------------------------------------------
def _agents():
    env = globals()["_ENV"]
    agents = getattr(env, "agents", None) or getattr(env, "possible_agents", None)
    blue = [a for a in agents if str(a).startswith("blue")]
    assert blue, f"no blue agents exposed; agents={agents}"
    globals()["_BLUE"] = blue
    return f"{len(blue)} blue agents, e.g. {blue[:2]}"


def _action_spaces():
    env = globals()["_ENV"]
    blue = globals()["_BLUE"]
    sizes = {}
    for a in blue:
        sp = env.action_space(a) if hasattr(env, "action_space") else env.get_action_space(a)
        n = getattr(sp, "n", None)
        if n is None and hasattr(sp, "nvec"):  # MultiDiscrete
            n = int(np.prod(sp.nvec))
        assert n is not None, f"could not read action-space size for {a}: {sp}"
        sizes[a] = int(n)
    globals()["_ASIZES"] = sizes
    return f"action-space sizes per blue agent: {sizes}"


def _reset_obs():
    env = globals()["_ENV"]
    out = env.reset(seed=0)
    obs = out[0] if isinstance(out, tuple) else out
    assert isinstance(obs, dict), f"expected per-agent obs dict, got {type(obs)}"
    blue = globals()["_BLUE"]
    shapes = {a: np.asarray(obs[a]).shape for a in blue if a in obs}
    assert shapes, "no blue observations returned from reset"
    globals()["_OBS_SHAPES"] = shapes
    return f"reset obs is a per-agent dict; blue obs shapes: {shapes}"


def _single_step():
    env = globals()["_ENV"]
    blue = globals()["_BLUE"]
    sizes = globals()["_ASIZES"]
    rng = np.random.default_rng(0)
    actions = {a: int(rng.integers(0, sizes[a])) for a in blue}
    out = env.step(actions)
    assert isinstance(out, tuple) and len(out) == 5, (
        f"expected 5-tuple (obs,rew,term,trunc,info) dicts, got len={len(out) if isinstance(out,tuple) else type(out)}"
    )
    obs, rew, term, trunc, info = out
    assert isinstance(rew, dict), f"reward should be a per-agent dict, got {type(rew)}"
    blue_r = {a: rew[a] for a in blue if a in rew}
    assert blue_r, "no blue reward returned"
    globals()["_LAST_REW"] = sum(blue_r.values())
    return f"step OK; blue reward sum={sum(blue_r.values()):.3f}; reward keys={list(rew)[:3]}..."


# --------------------------------------------------------------------------
# Phase 1b: sanity checks (the plumbing must be MEANINGFUL, not just non-crashing)
# --------------------------------------------------------------------------
def _episode_terminates():
    env = globals()["_ENV"]; blue = globals()["_BLUE"]; sizes = globals()["_ASIZES"]
    env.reset(seed=1)
    rng = np.random.default_rng(1)
    rewards, last_obs = [], None
    done = False
    for t in range(200):
        actions = {a: int(rng.integers(0, sizes[a])) for a in blue}
        obs, rew, term, trunc, info = env.step(actions)
        rewards.append(sum(rew[a] for a in blue if a in rew))
        last_obs = obs
        done = _is_done(term, trunc)
        if done:
            break
    assert done, "episode never terminated or truncated within 200 steps"
    assert np.std(rewards) > 0 or len(set(np.round(rewards, 6))) > 1, \
        "reward was constant across the whole episode -- actions may not be affecting the env"
    return f"episode ended at t={t}; reward mean={np.mean(rewards):.3f} std={np.std(rewards):.3f}"


def _actions_matter():
    """Random policy vs all-Sleep (index 0) should yield different total reward."""
    env = globals()["_ENV"]; blue = globals()["_BLUE"]; sizes = globals()["_ASIZES"]

    def run(policy):
        env.reset(seed=2)
        rng = np.random.default_rng(2)
        tot = 0.0
        for t in range(100):
            if policy == "sleep":
                actions = {a: 0 for a in blue}
            else:
                actions = {a: int(rng.integers(0, sizes[a])) for a in blue}
            obs, rew, term, trunc, info = env.step(actions)
            tot += sum(rew[a] for a in blue if a in rew)
            if _is_done(term, trunc):
                break
        return tot

    r_sleep, r_random = run("sleep"), run("random")
    assert abs(r_sleep - r_random) > 1e-6, (
        f"all-Sleep and random policies gave the SAME total reward "
        f"({r_sleep:.3f}); the action plumbing is probably not connected")
    return f"reward responds to actions: sleep={r_sleep:.2f} vs random={r_random:.2f}"


def _seed_determinism():
    env = globals()["_ENV"]; blue = globals()["_BLUE"]; sizes = globals()["_ASIZES"]

    def run():
        env.reset(seed=3)
        rng = np.random.default_rng(3)
        tot = 0.0
        for _ in range(40):
            actions = {a: int(rng.integers(0, sizes[a])) for a in blue}
            obs, rew, term, trunc, info = env.step(actions)
            tot += sum(rew[a] for a in blue if a in rew)
        return tot

    a, b = run(), run()
    assert abs(a - b) < 1e-6, f"same seed gave different totals ({a} vs {b}) -- nondeterministic"
    return f"seed=3 reproducible (total={a:.3f})"


# --------------------------------------------------------------------------
# Phase 2: the project adapter end-to-end
# --------------------------------------------------------------------------
def _project_adapter():
    from defendertom.envs.cage4_wrapper import CAGE4Env
    env = CAGE4Env(max_episode_steps=50, use_surrogate=False)  # real CybORG
    d_obs, a_obs = env.reset(seed=0)
    d_obs = np.asarray(d_obs)
    assert d_obs.ndim == 1, f"defender obs must be a 1-D vector, got shape {d_obs.shape}"
    rewards = []
    for t in range(30):
        step = env.step(int(t % 5), 0)  # arbitrary defender actions; attacker internal
        rewards.append(step.defender_reward)
        assert np.asarray(step.defender_obs).shape == d_obs.shape, "obs shape changed mid-episode"
        if step.terminated or step.truncated:
            break
    assert np.std(rewards) >= 0  # smoke
    return (f"CAGE4Env stepped {t+1} times; obs dim={d_obs.shape[0]}; "
            f"reward mean={np.mean(rewards):.3f}")


if __name__ == "__main__":
    print("=" * 70)
    print("CAGE-4 / CybORG validation")
    print("=" * 70)

    ok = True
    ok &= check("0.1 import CybORG", _imports)
    ok &= check("0.2 build EnterpriseScenarioGenerator + CybORG", _scenario)
    ok &= check("0.3 wrap CybORG (EnterpriseMAE / BlueFlatWrapper)", _wrap)
    if ok:
        check("1.1 blue agents exposed", _agents)
        check("1.2 per-agent action spaces readable", _action_spaces)
        check("1.3 reset returns per-agent obs dict", _reset_obs)
        check("1.4 single step returns (obs,rew,term,trunc,info) dicts", _single_step)
        check("1.5 episode terminates and reward varies", _episode_terminates)
        check("1.6 actions actually affect reward", _actions_matter)
        check("1.7 same seed is reproducible", _seed_determinism)
        check("2.1 project CAGE4Env adapter runs end-to-end", _project_adapter)

    print("\n" + "=" * 70)
    n_fail = sum(1 for s, *_ in results if s == FAIL)
    print(f"SUMMARY: {len(results)-n_fail} passed, {n_fail} failed")
    if n_fail:
        print("\nCAGE-4 is NOT validated. Do not report CAGE-4 numbers until all")
        print("checks pass. The first FAIL above tells you which layer to fix.")
        sys.exit(1)
    print("\nAll checks passed: the CAGE-4 plumbing is correct. (This says nothing")
    print("about whether DefenderToM performs well -- that's the experiment.)")
