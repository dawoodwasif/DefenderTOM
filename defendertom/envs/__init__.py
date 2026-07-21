from defendertom.envs.base import IRSEnv, EnvStep
from defendertom.envs.can_defender import CANDefenderEnv
from defendertom.envs.cage4_wrapper import CAGE4Env
from defendertom.envs.ics_grid import ICSGridEnv

__all__ = ["IRSEnv", "EnvStep", "CANDefenderEnv", "CAGE4Env", "ICSGridEnv"]


def make_env(name: str, **kwargs):
    """Factory function for environments."""
    name = name.lower()
    if name in ("can", "can_defender", "candefender"):
        return CANDefenderEnv(**kwargs)
    elif name in ("cage4", "cage_4", "cage-4"):
        return CAGE4Env(**kwargs)
    elif name in ("ics", "ics_grid", "scada", "scada_grid"):
        return ICSGridEnv(**kwargs)
    else:
        raise ValueError(f"Unknown environment: {name}")
