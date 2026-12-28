"""Import shim for the official CAGE-4 simulator (bundled, unmodified, commit 8c3c50c).

CybORG imports ray only to declare one unused wrapper class; a stub avoids a
multi-gigabyte install. `enable_fast_path` skips a full-state snapshot that the
reward calculators compute and never read, and uses a cheaper hash for IP addresses; tests/test_cage.py checks that the
trajectories and rewards are identical with and without it.
"""
import os
import sys
import types
import warnings
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
CAGE_COMMIT = "8c3c50ca54b176c2de199847944e8dcc035497e3"
_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "cage-challenge-4"


def install():
    warnings.filterwarnings("ignore")
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    if "ray" not in sys.modules:
        class MultiAgentEnv:  # noqa: D401
            """Stub."""
        names = ["ray", "ray.rllib", "ray.rllib.env", "ray.rllib.env.multi_agent_env"]
        mods = {n: types.ModuleType(n) for n in names}
        mods[names[2]].MultiAgentEnv = MultiAgentEnv
        mods[names[3]].MultiAgentEnv = MultiAgentEnv
        sys.modules.update(mods)


_ORIG = {}


def enable_fast_path(on=True):
    install()
    from CybORG.Shared.RewardCalculator import RewardCalculator, EmptyRewardCalculator
    _ORIG.setdefault("calc", RewardCalculator.calculate_simulation_reward)

    def fast(self, ec):
        return self.calculate_reward({}, ec.action, ec.observation, ec.done, ec.state)
    RewardCalculator.calculate_simulation_reward = fast if on else _ORIG["calc"]
    import ipaddress
    _ORIG.setdefault("hash", ipaddress.IPv4Address.__hash__)
    ipaddress.IPv4Address.__hash__ = (lambda self: self._ip) if on else _ORIG["hash"]
