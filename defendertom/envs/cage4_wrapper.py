"""CAGE-4 (CybORG) wrapper, extended with belief-bearing attackers.

The CAGE Challenge 4 environment is an external dependency
(see https://github.com/cage-challenge/cage-challenge-4). When it is
installed, this wrapper exposes its native interface conformed to our
IRSEnv API and overrides the scripted red agents with belief-bearing
attackers from defendertom.attackers.

When CAGE-4 is *not* installed, we fall back to a structurally-similar
surrogate (an enterprise-network POSG) so that the codebase is runnable
end-to-end on a fresh machine. Results from the surrogate should not
be used in the final paper; the surrogate exists for development and CI.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from defendertom.envs.base import IRSEnv, EnvStep


_CAGE4_IMPORT_ERROR = None

try:
    from CybORG import CybORG  # type: ignore
    _HAS_CAGE4 = True
except Exception as e:  # pragma: no cover - depends on user environment
    CybORG = None  # type: ignore
    _HAS_CAGE4 = False
    _CAGE4_IMPORT_ERROR = e


@dataclass
class CAGE4Config:
    num_subnets: int = 5
    hosts_per_subnet: int = 4
    max_episode_steps: int = 200
    crown_jewel_subnet: int = 0


class CAGE4Env(IRSEnv):
    """Wrapper around the official CAGE-4 / CybORG environment.

    Falls back to an internal surrogate when CAGE-4 is not installed.
    The surrogate models a multi-subnet enterprise network with the
    same action-space partition (defense vs. observation-shaping) as
    CAN-Defender, so that all baselines and DefenderToM can run
    uniformly across both environments.
    """

    def __init__(
        self,
        num_subnets: int = 5,
        max_episode_steps: int = 200,
        attacker_type: int = 0,
        use_surrogate: bool | None = None,
        hosts_per_subnet: int = 4,
        crown_jewel_subnet: int = 0,
        **kwargs,
    ):
        self.cfg = CAGE4Config(
            num_subnets=num_subnets,
            hosts_per_subnet=hosts_per_subnet,
            max_episode_steps=max_episode_steps,
            crown_jewel_subnet=crown_jewel_subnet,
        )
        self._attacker_type = attacker_type
        # v2: be explicit and honest about which environment is in use.
        # The surrogate is a development/CI stand-in and its numbers MUST NOT be
        # reported as CAGE-4 results. Resolution order:
        #   - use_surrogate=False  -> require real CybORG (raise if unavailable)
        #   - use_surrogate=True   -> surrogate, clearly labeled as such
        #   - use_surrogate=None   -> use real CybORG if importable, else surrogate
        #     but record the mode so downstream tables can be labeled correctly.
        from defendertom.envs import cage4_wrapper as _self_mod
        cyborg_available = getattr(_self_mod, "CybORG", None) is not None
        if use_surrogate is False and not cyborg_available:
            raise RuntimeError(
                "CAGE-4 requested (use_surrogate=False) but CybORG is not "
                "installed. Install it and wire _init_cage4(), or pass "
                "use_surrogate=True to run the development surrogate. The "
                "surrogate's numbers are NOT CAGE-4 results."
            )
        if use_surrogate is None:
            self._use_surrogate = not cyborg_available
        else:
            self._use_surrogate = use_surrogate
        # Label every step's info and expose a property so eval/plotting can
        # mark surrogate-derived numbers instead of mislabeling them as CAGE-4.
        self.env_mode = "surrogate" if self._use_surrogate else "cage4_cyborg"

        # Store extra kwargs for CybORG initialization if needed later.
        self._kwargs = kwargs

        if self._use_surrogate:
            self._init_surrogate()
        else:  # pragma: no cover - requires CAGE-4
            self._init_cage4()

    # ----- properties (same shape in either mode) -----

    @property
    def defender_obs_dim(self) -> int:
        # In CAGE-4 mode the dim is the concatenation of the blue agents'
        # observation vectors (discovered at init); see _encode_cage4_defender_obs.
        if not self._use_surrogate and getattr(self, "_cage4_def_dim", None):
            return self._cage4_def_dim
        # Surrogate (v7): shared CAN-layout convention, N = N_h hosts:
        #   [ ids(N) | compromise(N) | decoy(N) | critical(N) | m, step, mon ]
        N_h = self.cfg.num_subnets * self.cfg.hosts_per_subnet
        return 4 * N_h + 3

    @property
    def attacker_obs_dim(self) -> int:
        if not self._use_surrogate and getattr(self, "_cage4_def_dim", None):
            return self._cage4_def_dim  # attacker side mirrors defender vector in CAGE-4
        N_h = self.cfg.num_subnets * self.cfg.hosts_per_subnet
        return 3 * N_h + 1

    @property
    def num_defender_actions(self) -> int:
        N_h = self.cfg.num_subnets * self.cfg.hosts_per_subnet
        if not self._use_surrogate and getattr(self, "_cage4_def_dim", None):
            # CAGE-4 real path (legacy modeling choice): isolate/patch/restore per
            # host + monitor + noop + decoy host/service per subnet.
            return 3 * N_h + 2 + 2 * self.cfg.num_subnets
        # Surrogate CAN-layout: isolate(N) patch(N) escalate noop decoy(N) false(N)
        return 4 * N_h + 2

    @property
    def num_attacker_actions(self) -> int:
        N_h = self.cfg.num_subnets * self.cfg.hosts_per_subnet
        # scan / exploit per host + lateral move + wait
        return 2 * N_h + 2

    @property
    def obs_shaping_actions(self) -> list[int]:
        N_h = self.cfg.num_subnets * self.cfg.hosts_per_subnet
        if not self._use_surrogate and getattr(self, "_cage4_def_dim", None):
            start = 3 * N_h + 2
            return list(range(start, start + 2 * self.cfg.num_subnets))
        # Surrogate CAN-layout: obs-shaping = decoy(N) + false-telemetry(N).
        return list(range(2 * N_h + 2, 4 * N_h + 2))

    @property
    def attacker_type(self) -> int:
        return self._attacker_type

    # ----- surrogate impl -----

    def _init_surrogate(self) -> None:
        self._rng = np.random.default_rng(0)
        N_h = self.cfg.num_subnets * self.cfg.hosts_per_subnet
        self._N_h = N_h
        self._reward_shaping = bool(self._kwargs.get("reward_shaping", False))

        # v7 CAN-layout surrogate: per-host staged compromise (0=clean,
        # 1=foothold, 2=root). Crown-jewel subnet hosts are the safety-critical
        # assets. Distinct from CAN (single bus) and ICS-Grid (index coupling):
        # here the attacker performs explicit LATERAL movement inside a subnet.
        self.compromise = np.zeros(N_h, dtype=np.int32)
        self.scanned = np.zeros(N_h, dtype=bool)
        self._scan_intel = np.zeros(N_h)
        self.is_decoy = np.zeros(N_h, dtype=bool)
        self.is_critical = np.zeros(N_h, dtype=bool)
        H = self.cfg.hosts_per_subnet
        cj = self.cfg.crown_jewel_subnet
        self.is_critical[cj * H:(cj + 1) * H] = True
        self.mission_progress = 0.0
        self.crown_jewel_compromised = False
        self.step_count = 0
        self._monitoring = False

    # ----- official CAGE-4 / CybORG impl -----

    def _init_cage4(self) -> None:  # pragma: no cover
        """Initialize the official CybORG/CAGE-4 backend."""
        if not _HAS_CAGE4 or CybORG is None:
            raise ImportError(
                "CybORG/CAGE-4 import failed, even though the package may be installed.\n"
                f"Original import error: {_CAGE4_IMPORT_ERROR}\n\n"
                "Run this command to verify the active Python environment:\n"
                'python -c "import sys; print(sys.executable); import CybORG; print(CybORG.__file__)"'
            )

        self._rng = np.random.default_rng(0)
        self._N_h = self.cfg.num_subnets * self.cfg.hosts_per_subnet
        self.step_count = 0
        self._last_cage4_obs: Any = None

        try:
            from CybORG.Simulator.Scenarios import EnterpriseScenarioGenerator
            from CybORG.Agents import SleepAgent, EnterpriseGreenAgent, DiscoveryFSRed
        except Exception as e:
            raise ImportError(
                "CybORG imported, but CAGE-4 scenario classes could not be imported.\n"
                f"Original error: {e}"
            )

        seed = self._kwargs.get("seed", 0)

        sg = EnterpriseScenarioGenerator(
            blue_agent_class=SleepAgent,
            green_agent_class=EnterpriseGreenAgent,
            red_agent_class=DiscoveryFSRed,
            steps=self.cfg.max_episode_steps,
        )

        self._cage4_env = CybORG(
            scenario_generator=sg,
            seed=seed,
        )

        # v3.1 FIX: CAGE-4's integer-action / fixed-vector interface only exists
        # through a multi-agent wrapper. Raw CybORG.step() reads its first arg as
        # an agent NAME, which is why passing an action dict raised
        # "Agent {...} not in any team". Wrap with EnterpriseMAE (CAGE-4's
        # canonical MARL wrapper); fall back to BlueFlatWrapper.
        wrapped = None
        for modpath, cls in [
            ("CybORG.Agents.Wrappers.EnterpriseMAE", "EnterpriseMAE"),
            ("CybORG.Agents.Wrappers", "BlueFlatWrapper"),
            ("CybORG.Agents.Wrappers.BlueFlatWrapper", "BlueFlatWrapper"),
        ]:
            try:
                mod = __import__(modpath, fromlist=[cls])
                wrapped = getattr(mod, cls)(env=self._cage4_env)
                self._cage4_wrapper_name = cls
                break
            except Exception:
                continue
        if wrapped is None:
            raise ImportError(
                "Could not wrap CybORG with EnterpriseMAE or BlueFlatWrapper. "
                "CAGE-4 needs one of these for the integer/flat interface."
            )
        self._cage4_env = wrapped

        # Probe one reset to discover blue agents and per-agent obs sizes, then
        # cache them so defender_obs_dim is stable for the whole run.
        out = self._cage4_env.reset(seed=seed)
        obs0 = out[0] if isinstance(out, tuple) else out
        agents = getattr(self._cage4_env, "agents", None) or \
            getattr(self._cage4_env, "possible_agents", None) or list(obs0.keys())
        self._blue_agent_list = sorted(a for a in agents if str(a).startswith("blue"))
        # Fixed per-agent observation length (from the probe), in agent order.
        self._cage4_obs_lens = [int(np.asarray(obs0[a]).ravel().shape[0])
                                for a in self._blue_agent_list]
        self._cage4_def_dim = int(sum(self._cage4_obs_lens))
        self._last_cage4_obs = obs0
    def reset(self, *, seed: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        if self._use_surrogate:
            if seed is not None:
                self._rng = np.random.default_rng(seed)

            self.compromise[:] = 0
            self.scanned[:] = False
            self._scan_intel[:] = 0.0
            self.is_decoy[:] = False
            self.mission_progress = 0.0
            self.crown_jewel_compromised = False
            self.step_count = 0
            self._monitoring = False

            return self._defender_obs(), self._attacker_obs()

        return self._cage4_reset(seed=seed)

    def _cage4_reset(self, seed: int | None = None) -> tuple[np.ndarray, np.ndarray]:  # pragma: no cover
        self.step_count = 0

        # Different CybORG versions expose reset differently.
        try:
            out = self._cage4_env.reset(seed=seed)
        except TypeError:
            out = self._cage4_env.reset()

        # Gymnasium-style reset: obs, info
        if isinstance(out, tuple) and len(out) == 2:
            obs, _info = out
        else:
            obs = out

        self._last_cage4_obs = obs

        defender_obs = self._encode_cage4_defender_obs(obs)
        attacker_obs = self._encode_cage4_attacker_obs(obs)

        return defender_obs, attacker_obs

    def step(self, defender_action: int, attacker_action: int) -> EnvStep:
        if not self._use_surrogate:  # pragma: no cover
            return self._cage4_step(defender_action, attacker_action)

        return self._surrogate_step(defender_action, attacker_action)

    def _cage4_step(self, defender_action: int, attacker_action: int) -> EnvStep:  # pragma: no cover
        """Step the official CybORG/CAGE-4 backend.

        v3 FIX: CAGE-4's CybORG is a MULTI-AGENT environment. Its step() expects
        a mapping {agent_name: Action} (one action per active blue agent), not a
        single integer. v2 passed a bare int, so CybORG interpreted the index as
        an agent id and raised `Agent <n> not in any team`. We now build a proper
        per-blue-agent action dict.

        NOTE: the exact step()/reward API varies across CybORG versions. This
        adapter targets CAGE-4 (CybORG 3.x). It MUST be validated against your
        installed version before any CAGE-4 number is reported -- run
        tests/test_cage4_adapter.py on the machine that has CybORG. Until that
        passes, treat CAGE-4 as unsupported and do not report CAGE-4 results.
        """
        self.step_count += 1

        action_dict = self._map_defender_action_to_cage4(defender_action)

        # Multi-agent API first; fall back to single-agent signatures.
        try:
            out = self._cage4_env.step(actions=action_dict)
        except TypeError:
            # Some versions take a positional dict, or (agent, action).
            try:
                out = self._cage4_env.step(action_dict)
            except Exception as e:
                raise RuntimeError(
                    "CAGE-4 step() did not accept a multi-agent action dict. "
                    "Adapter needs adjustment for your CybORG version; see "
                    "tests/test_cage4_adapter.py. Underlying error: " + repr(e)
                )

        # Parse output (Gym 4-tuple, Gymnasium 5-tuple, or CybORG Results).
        def _flag(x):
            if isinstance(x, dict):
                return bool(x["__all__"]) if "__all__" in x else any(bool(v) for v in x.values())
            return bool(x)

        if isinstance(out, tuple) and len(out) == 4:
            obs, reward, done, info = out
            terminated, truncated = _flag(done), self.step_count >= self.cfg.max_episode_steps
        elif isinstance(out, tuple) and len(out) == 5:
            obs, reward, terminated, truncated, info = out
            terminated, truncated = _flag(terminated), _flag(truncated)
        else:
            # CybORG Results-style object.
            obs = getattr(out, "observation", out)
            reward = getattr(out, "reward", 0.0)
            terminated = _flag(getattr(out, "done", False))
            truncated = self.step_count >= self.cfg.max_episode_steps
            info = getattr(out, "info", {}) or {}

        self._last_cage4_obs = obs
        defender_obs = self._encode_cage4_defender_obs(obs)
        attacker_obs = self._encode_cage4_attacker_obs(obs)
        defender_reward = self._aggregate_blue_reward(reward)
        attacker_reward = -defender_reward

        info_dict = dict(info) if isinstance(info, dict) else {"raw_info": info}
        info_dict["env_mode"] = "cage4_cyborg"
        info_dict["obs_shaping"] = self.is_obs_shaping(defender_action)
        info_dict["mission_progress"] = self.step_count / self.cfg.max_episode_steps
        info_dict["blue_reward"] = defender_reward
        # HONEST GUARD: red runs internally in CAGE-4, so a clean per-episode
        # "attacker success" is not defined by this adapter. We do NOT emit a
        # fabricated success flag. Define it from CybORG state (e.g. compromise
        # of critical servers / mission impact) before reporting any CAGE-4
        # attacker-success number.
        info_dict["cage4_attacker_success_defined"] = False

        return EnvStep(
            defender_obs=defender_obs,
            attacker_obs=attacker_obs,
            defender_reward=defender_reward,
            attacker_reward=attacker_reward,
            terminated=bool(terminated),
            truncated=bool(truncated),
            info=info_dict,
        )

    def _blue_agents(self) -> list[str]:  # pragma: no cover
        """Return the active blue agent names (cached from init probe)."""
        cached = getattr(self, "_blue_agent_list", None)
        if cached:
            return cached
        env = self._cage4_env
        agents = (getattr(env, "agents", None) or getattr(env, "possible_agents", None)
                  or getattr(env, "active_agents", None) or [])
        return [a for a in agents if str(a).startswith("blue_agent")]

    def _agent_action_size(self, agent: str) -> int:  # pragma: no cover
        env = self._cage4_env
        sp = None
        if hasattr(env, "action_space"):
            try:
                sp = env.action_space(agent)
            except TypeError:
                sp = getattr(env, "action_space")
        if sp is None and hasattr(env, "get_action_space"):
            sp = env.get_action_space(agent)
        if isinstance(sp, int):
            return int(sp) if sp else 1
        n = getattr(sp, "n", None)
        if n is None and hasattr(sp, "nvec"):
            n = int(np.prod(sp.nvec))
        if n is None and isinstance(sp, dict):
            n = len(sp.get("action", [1]))
        return int(n) if n else 1

    def _map_defender_action_to_cage4(self, defender_action: int):  # pragma: no cover
        """Map our single integer defender action to a CAGE-4 action dict.

        Returns {agent_name: int} for every active blue agent. The integer
        selects an action for the lead blue agent (blue_agent_0); the other
        blue agents take action 0 (Sleep/Monitor).

        NOTE: collapsing one defender action onto five blue agents is a MODELING
        choice, not a fix. If your formalization means all five agents to be
        controlled, change this mapping (and the action-space size the agent is
        built with) accordingly.
        """
        blue = self._blue_agents()
        if not blue:
            raise RuntimeError("No blue agents found; cannot build a CAGE-4 action dict.")
        action_dict = {}
        for i, agent in enumerate(blue):
            n = self._agent_action_size(agent)
            action_dict[agent] = (int(defender_action) % n) if i == 0 else 0
        return action_dict

    def _aggregate_blue_reward(self, reward) -> float:  # pragma: no cover
        """Sum the blue-team reward across blue agents (CybORG returns a dict)."""
        if isinstance(reward, dict):
            vals = [v for k, v in reward.items() if str(k).startswith("blue")]
            if not vals:
                vals = list(reward.values())
            return float(sum(vals))
        return self._to_scalar_reward(reward)

    def _encode_cage4_obs_dict(self, obs: Any) -> np.ndarray:  # pragma: no cover
        """Concatenate the blue agents' observation vectors in a fixed agent
        order into a single fixed-length vector.

        Each agent's vector is padded/truncated to the length discovered at
        init (`_cage4_obs_lens`), so the output dimension is constant across the
        episode regardless of CybORG's per-step obs-space changes. This is a
        functional, information-preserving-by-concatenation encoding; if you
        want a structured encoding (per-host compromise, etc.) replace this with
        a parser over CybORG's observation dict.
        """
        lens = self._cage4_obs_lens
        parts = []
        if isinstance(obs, dict):
            for agent, L in zip(self._blue_agent_list, lens):
                v = np.asarray(obs.get(agent, np.zeros(L)), dtype=np.float32).ravel()
                if v.shape[0] < L:
                    v = np.concatenate([v, np.zeros(L - v.shape[0], dtype=np.float32)])
                parts.append(v[:L])
        else:
            # Single array fallback.
            flat = np.asarray(obs, dtype=np.float32).ravel()
            total = int(sum(lens))
            v = np.zeros(total, dtype=np.float32)
            v[:min(total, flat.shape[0])] = flat[:min(total, flat.shape[0])]
            return v
        return np.concatenate(parts).astype(np.float32)

    def _encode_cage4_defender_obs(self, obs: Any) -> np.ndarray:  # pragma: no cover
        """Convert native CybORG observation to DefenderToM fixed-size vector."""
        return self._encode_cage4_obs_dict(obs)

    def _encode_cage4_attacker_obs(self, obs: Any) -> np.ndarray:  # pragma: no cover
        """Convert native CybORG observation to attacker fixed-size vector.

        Red runs internally in CAGE-4, so there is no separate attacker
        observation; we mirror the (blue) state vector. The attacker-side
        metrics still need a principled definition (see _cage4_step).
        """
        return self._encode_cage4_obs_dict(obs)

    def _flatten_numeric_obs(self, obs: Any) -> np.ndarray:  # pragma: no cover
        """Best-effort numeric flattening for CybORG observations.

        This keeps the rest of the code runnable even if CybORG returns nested
        dictionaries, arrays, tuples, or objects. Strings and non-numeric
        objects are ignored.
        """
        values: list[float] = []

        def visit(x: Any) -> None:
            if x is None:
                return

            if isinstance(x, (int, float, bool, np.integer, np.floating)):
                values.append(float(x))
                return

            if isinstance(x, np.ndarray):
                try:
                    arr = x.astype(np.float32).flatten()
                    values.extend(arr.tolist())
                except (TypeError, ValueError):
                    pass
                return

            if isinstance(x, dict):
                for v in x.values():
                    visit(v)
                return

            if isinstance(x, (list, tuple)):
                for v in x:
                    visit(v)
                return

            # Some CybORG observations may have a method that returns a dict.
            if hasattr(x, "to_dict"):
                try:
                    visit(x.to_dict())
                except Exception:
                    pass
                return

            # Ignore strings, enums, action names, classes, and other objects.

        visit(obs)

        return np.asarray(values, dtype=np.float32)

    def _to_scalar_reward(self, reward: Any) -> float:  # pragma: no cover
        """Convert CybORG reward output to one scalar defender reward."""
        if isinstance(reward, (int, float, bool, np.integer, np.floating)):
            return float(reward)

        if isinstance(reward, dict):
            vals = [
                float(v)
                for v in reward.values()
                if isinstance(v, (int, float, bool, np.integer, np.floating))
            ]
            return float(np.mean(vals)) if vals else 0.0

        if isinstance(reward, np.ndarray):
            if reward.size == 0:
                return 0.0
            return float(np.mean(reward.astype(np.float32)))

        if isinstance(reward, (list, tuple)):
            vals = [
                float(v)
                for v in reward
                if isinstance(v, (int, float, bool, np.integer, np.floating))
            ]
            return float(np.mean(vals)) if vals else 0.0

        return 0.0

    # ----- surrogate step -----

    def _surrogate_step(self, da: int, aa: int) -> EnvStep:
        N = self._N_h
        H = self.cfg.hosts_per_subnet
        info: dict[str, Any] = {"obs_shaping": self.is_obs_shaping(da)}
        prev_comp = self.compromise.copy()
        def_cost = 0.0

        # ---- defender action (CAN layout) ----
        if 0 <= da < N:
            self.compromise[da] = 0
            self._scan_intel[da] = 0.0
            def_cost = 0.05
        elif N <= da < 2 * N:
            self.compromise[da - N] = 0
            def_cost = 0.15
        elif da == 2 * N:
            self._monitoring = True
            def_cost = 0.01
        elif da == 2 * N + 1:
            def_cost = 0.0
        elif 2 * N + 2 <= da < 3 * N + 2:
            self.is_decoy[da - (2 * N + 2)] = True
            def_cost = 0.03
        elif 3 * N + 2 <= da < 4 * N + 2:
            def_cost = 0.01
            info["false_frame_target"] = da - (3 * N + 2)

        # ---- attacker action ----
        att_reward = 0.0
        if 0 <= aa < N:
            self.scanned[aa] = True
            self._scan_intel[aa] = 1.0
        elif N <= aa < 2 * N:
            tgt = aa - N
            if self.is_decoy[tgt]:
                info["decoy_hit"] = tgt
            else:
                p = 0.55 if self._scan_intel[tgt] > 0.5 else 0.28
                if self._rng.random() < p:
                    self.compromise[tgt] = min(2, self.compromise[tgt] + 1)
                    if self.is_critical[tgt] and self.compromise[tgt] >= 2:
                        self.crown_jewel_compromised = True
                        att_reward += 1.0
        elif aa == 2 * N:
            # Lateral movement: spread a foothold within a compromised host's subnet.
            compromised = np.where(self.compromise > 0)[0]
            if len(compromised) > 0:
                src = int(self._rng.choice(compromised))
                s = src // H
                neigh = np.arange(s * H, min(N, (s + 1) * H))
                neigh = [j for j in neigh if not self.is_decoy[j]]
                if neigh and self._rng.random() < 0.45:
                    nxt = int(self._rng.choice(neigh))
                    self.compromise[nxt] = max(1, self.compromise[nxt])
        # else: wait
        self._scan_intel *= 0.95

        self.step_count += 1
        any_crit_footholded = bool(np.any(self.compromise[self.is_critical] >= 1))
        progress_delta = 0.0 if any_crit_footholded else (1.0 / self.cfg.max_episode_steps)
        self.mission_progress += progress_delta

        def_reward = progress_delta - def_cost - 0.01 * float(self.compromise.sum())
        if any_crit_footholded:
            def_reward -= 0.05
        if self.crown_jewel_compromised:
            def_reward -= 0.5
        if self._reward_shaping:
            shaping = 0.0
            if "decoy_hit" in info:
                shaping += 0.3
            cleared = (prev_comp >= 1) & (self.compromise < prev_comp) & self.is_critical
            if bool(cleared.any()):
                shaping += 0.3 * float(cleared.sum())
            def_reward += shaping
            info["shaping_bonus"] = shaping
        att_reward -= 0.02

        terminated = bool(self.crown_jewel_compromised or self.mission_progress >= 1.0)
        truncated = self.step_count >= self.cfg.max_episode_steps

        info["crown_jewel_compromised"] = self.crown_jewel_compromised
        info["mission_progress"] = self.mission_progress
        info["any_safety_compromised"] = self.crown_jewel_compromised
        info["num_decoys"] = int(self.is_decoy.sum())

        return EnvStep(
            defender_obs=self._defender_obs(),
            attacker_obs=self._attacker_obs(false_action=da),
            defender_reward=def_reward,
            attacker_reward=att_reward,
            terminated=terminated,
            truncated=truncated,
            info=info,
        )

    def _defender_obs(self) -> np.ndarray:
        N = self._N_h
        fn = 0.20 * (0.5 if self._monitoring else 1.0)
        fp = 0.05
        ids = np.zeros(N)
        for i in range(N):
            if self.compromise[i] > 0:
                ids[i] = 1.0 if self._rng.random() > fn else 0.0
            else:
                ids[i] = 1.0 if self._rng.random() < fp else 0.0
        obs = np.concatenate([
            ids,
            self.compromise.astype(np.float32) / 2.0,
            self.is_decoy.astype(np.float32),
            self.is_critical.astype(np.float32),
            np.array([self.mission_progress,
                      self.step_count / self.cfg.max_episode_steps,
                      float(self._monitoring)]),
        ]).astype(np.float32)
        return obs

    def _attacker_obs(self, false_action: int | None = None) -> np.ndarray:
        N = self._N_h
        scan_view = np.where(self.scanned, self.compromise.astype(np.float32) / 2.0,
                             -1.0 * np.ones(N))
        banner = np.ones(N, dtype=np.float32)
        if false_action is not None and 3 * N + 2 <= false_action < 4 * N + 2:
            tgt = false_action - (3 * N + 2)
            banner[tgt] += self._rng.uniform(0.3, 0.8)
        obs = np.concatenate([
            scan_view, banner, self.compromise.astype(np.float32) / 2.0,
            np.array([self.step_count / self.cfg.max_episode_steps]),
        ]).astype(np.float32)
        return obs