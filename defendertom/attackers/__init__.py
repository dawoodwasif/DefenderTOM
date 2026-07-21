from defendertom.attackers.scripted import Level0Attacker
from defendertom.attackers.best_response import Level1Attacker
from defendertom.attackers.tom_attacker import Level2ToMAttacker
from defendertom.attackers.blackbox_ppo import BlackBoxPPOAttacker
from defendertom.attackers.misspecified import MisspecifiedAttacker

ATTACKER_REGISTRY = {
    "level_0": Level0Attacker,
    "level_1": Level1Attacker,
    "level_2": Level2ToMAttacker,
    "blackbox": BlackBoxPPOAttacker,
    "misspecified": MisspecifiedAttacker,
}


def make_attacker(name: str, env, **kwargs):
    if name not in ATTACKER_REGISTRY:
        raise ValueError(f"Unknown attacker: {name}")
    return ATTACKER_REGISTRY[name](env=env, **kwargs)


__all__ = ["make_attacker", "ATTACKER_REGISTRY"]
