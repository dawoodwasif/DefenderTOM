from defendertom.agents.ppo_baseline import PPOBaseline
from defendertom.agents.hierarchical_marl import HierarchicalMARL
from defendertom.agents.hypergame import HypergameDefender
from defendertom.agents.defender_tom import DefenderToM
from defendertom.agents.deception_baselines import (
    StaticHoneypotDefender, ReactiveMTDDefender, BayesianStackelbergDefender,
)

AGENT_REGISTRY = {
    "ppo": PPOBaseline,
    "hierarchical_marl": HierarchicalMARL,
    "hypergame": HypergameDefender,
    "static_honeypot": StaticHoneypotDefender,
    "reactive_mtd": ReactiveMTDDefender,
    "bayesian_stackelberg": BayesianStackelbergDefender,
    "defender_tom": DefenderToM,
}


def make_agent(name: str, env, **kwargs):
    if name not in AGENT_REGISTRY:
        raise ValueError(f"Unknown agent: {name}")
    return AGENT_REGISTRY[name](env=env, **kwargs)


__all__ = ["make_agent", "AGENT_REGISTRY"]
