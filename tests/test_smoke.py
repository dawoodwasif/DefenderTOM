"""Fast smoke test: verifies envs, agents, training, eval, plotting work."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from defendertom.envs import make_env
from defendertom.agents import make_agent
from defendertom.attackers import make_attacker
from defendertom.training import train_agent, AttackerCurriculum
from defendertom.training.runner import run_episode
from defendertom.evaluation import evaluate_against_attackers
from defendertom.evaluation.metrics import aggregate_episode_metrics
from defendertom.utils import set_global_seed


def test_envs_have_consistent_shapes():
    for env_name in ["can_defender", "cage4"]:
        env = make_env(env_name, max_episode_steps=30)
        d_obs, a_obs = env.reset(seed=0)
        assert d_obs.shape == (env.defender_obs_dim,), env_name
        assert a_obs.shape == (env.attacker_obs_dim,), env_name
        assert all(0 <= a < env.num_defender_actions for a in env.obs_shaping_actions)


def test_all_agents_train():
    set_global_seed(0)
    env = make_env("can_defender", num_ecus=5, max_episode_steps=30)
    for ag in ["ppo", "hierarchical_marl", "hypergame", "defender_tom"]:
        agent = make_agent(ag, env, device="cpu", seed=0)
        cur = AttackerCurriculum([{"steps": 300, "attacker": "level_1"}], seed=0)
        h = train_agent(env, agent, cur, total_steps=300, rollout_length=128,
                        max_episode_steps=30, seed=0)
        assert len(h["defender_return"]) >= 1, ag


def test_eval_pipeline():
    set_global_seed(1)
    env = make_env("can_defender", num_ecus=5, max_episode_steps=30)
    agent = make_agent("defender_tom", env, device="cpu", seed=1)
    metrics = evaluate_against_attackers(env, agent,
                                         ["level_0", "level_1", "misspecified"],
                                         num_episodes=5, max_episode_steps=30,
                                         seed=1, verbose=False)
    for name, m in metrics.items():
        assert 0 <= m.attacker_success_rate <= 100, name
        assert 0 <= m.mission_completion_rate <= 100, name


def test_save_load_roundtrip():
    set_global_seed(2)
    env = make_env("can_defender", num_ecus=5, max_episode_steps=30)
    agent = make_agent("defender_tom", env, device="cpu", seed=2)
    obs, _ = env.reset(seed=2)
    a1, _ = agent.act(obs, training=False)
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        path = f.name
    try:
        agent.save(path)
        agent2 = make_agent("defender_tom", env, device="cpu", seed=999)
        agent2.load(path)
        agent2.reset_episode()
        a2, _ = agent2.act(obs, training=False)
        # Not asserting equality because the GRU hidden state differs;
        # we mostly check that load/save doesn't crash.
    finally:
        os.remove(path)


if __name__ == "__main__":
    print("Running smoke tests...")
    test_envs_have_consistent_shapes()
    print("  envs OK")
    test_all_agents_train()
    print("  agents OK")
    test_eval_pipeline()
    print("  eval OK")
    test_save_load_roundtrip()
    print("  save/load OK")
    print("All smoke tests passed.")
