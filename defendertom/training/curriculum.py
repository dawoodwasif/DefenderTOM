"""Attacker curriculum: schedules which attacker to face at each step."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from defendertom.attackers import make_attacker


@dataclass
class CurriculumStage:
    steps: int   # cumulative step count at which this stage ends
    attacker: str  # one of {"level_0", "level_1", "level_2", "mixed"}


class AttackerCurriculum:
    """Schedules attacker types over training.

    Stages are cumulative: the first stage with `steps > current_step` is
    active. The "mixed" stage samples uniformly across level_0/1/2.
    """

    def __init__(self, schedule: list[dict[str, Any]], seed: int = 0):
        self.stages = [CurriculumStage(s["steps"], s["attacker"]) for s in schedule]
        self._step = 0
        import numpy as np
        self.rng = np.random.default_rng(seed)

    def current_attacker_name(self) -> str:
        for stage in self.stages:
            if self._step < stage.steps:
                if stage.attacker == "mixed":
                    return str(self.rng.choice(["level_0", "level_1", "level_2"]))
                return stage.attacker
        # Past schedule: stay on last stage.
        last = self.stages[-1].attacker
        if last == "mixed":
            return str(self.rng.choice(["level_0", "level_1", "level_2"]))
        return last

    def advance(self, num_steps: int) -> None:
        self._step += num_steps

    def make_attacker(self, env, seed: int | None = None):
        name = self.current_attacker_name()
        return make_attacker(name, env, seed=seed if seed is not None else int(self.rng.integers(1 << 30)))

    @property
    def step(self) -> int:
        return self._step
