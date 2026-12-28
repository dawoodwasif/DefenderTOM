"""Adapter around the official CAGE-4 simulator.

Two strictly separate channels:
  * `View`  - everything a defender policy may read. Built only from the official
              blue observation vector (BlueFlatWrapper), from the results of the
              defender's own Analyse/Deploy actions, and from public scenario facts.
  * `Probe` - ground truth, used only for scoring after the fact.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import compat

compat.install()
from CybORG import CybORG  # noqa: E402
from CybORG.Agents import SleepAgent, EnterpriseGreenAgent  # noqa: E402
from CybORG.Agents.Wrappers import BlueFlatWrapper  # noqa: E402
from CybORG.Agents.Wrappers.BlueFlatWrapper import MAX_HOSTS, NUM_SUBNETS  # noqa: E402
from CybORG.Shared.BlueRewardMachine import BlueRewardMachine  # noqa: E402
from CybORG.Simulator.Actions.AbstractActions import Impact  # noqa: E402
from CybORG.Simulator.Scenarios import EnterpriseScenarioGenerator  # noqa: E402

DURATION = {"Sleep": 1, "Block": 1, "Allow": 1, "Analyse": 2, "DeployDecoy": 2, "Remove": 3, "Restore": 5}
OPERATIONAL = ("operational_zone_a_subnet", "operational_zone_b_subnet")
_REW = BlueRewardMachine("Blue")


def zone_weight(zone: str, phase: int) -> float:
    """Public loss weight of a zone: the larger of its local-work and impact penalties."""
    r = _REW.get_phase_rewards(phase)[zone]
    return float(max(-r["LWF"], -r["RIA"]))


@dataclass
class View:
    t: int = 0
    horizon: int = 500
    phase: int = 0
    hosts: list = field(default_factory=list)          # defended hosts, sorted
    zone: dict = field(default_factory=dict)           # host -> subnet
    agent_of: dict = field(default_factory=dict)       # host -> blue agent
    zones: dict = field(default_factory=dict)          # blue agent -> [subnets]
    proc_alert: set = field(default_factory=set)       # this step
    conn_alert: set = field(default_factory=set)       # this step
    analysed: dict = field(default_factory=dict)       # host -> malware found? (this step)
    completed: list = field(default_factory=list)      # own (type, target) finished this step
    decoys: dict = field(default_factory=dict)         # host -> live decoys the defender placed
    busy: dict = field(default_factory=dict)           # blue agent -> remaining ticks
    blocked: dict = field(default_factory=dict)        # subnet -> set(blocked sources)
    comms_blocked: dict = field(default_factory=dict)  # subnet -> set(sources mission policy forbids)

    def is_server(self, h):
        return "server" in h

    def weight(self, h):
        w = 0.5 * (zone_weight(self.zone[h], self.phase) + zone_weight(self.zone[h], min(2, self.phase + 1)))
        return w * (1.0 if self.is_server(h) else 0.5)


class _Flat(BlueFlatWrapper):
    """Keeps the raw per-agent observation so the defender can read its own Analyse output."""

    def observation_change(self, agent_name, observation):
        self.raw = getattr(self, "raw", {})
        self.raw[agent_name] = observation
        return super().observation_change(agent_name, observation)


class CageEnv:
    def __init__(self, red_cls, horizon=500, fast=True, drop=0.0, false=0.0):
        """drop / false: extra sensor loss and false alarms applied to the defender's view only."""
        compat.enable_fast_path(fast)
        self.red_cls, self.horizon, self.drop, self.false = red_cls, horizon, drop, false

    def reset(self, seed):
        sg = EnterpriseScenarioGenerator(blue_agent_class=SleepAgent, green_agent_class=EnterpriseGreenAgent,
                                         red_agent_class=self.red_cls, steps=self.horizon)
        self._cy = CybORG(sg, "sim", seed=seed)
        self._w = _Flat(self._cy)
        obs, _ = self._w.reset()
        self._labels = {}
        for a in self._w.possible_agents:
            for i, lab in enumerate(self._w.action_labels(a)):
                p = lab.split()
                if p[0] == "[Invalid]":
                    continue
                if p[0] in ("AllowTrafficZone", "BlockTrafficZone"):
                    self._labels[a, p[0][:5], (p[1], p[4])] = i
                elif len(p) == 2:
                    self._labels[a, p[0], p[1]] = i
                else:
                    self._labels[a, p[0], None] = i
        v = View(horizon=self.horizon)
        for a in self._w.possible_agents:
            v.zones[a] = self._w.subnets(a)
            v.busy[a] = 0
            for h in self._w.hosts(a):
                if (a, "Analyse", h) in self._labels:
                    v.agent_of[h] = a
                    v.zone[h] = next(z for z in v.zones[a] if z in h)
        v.hosts = sorted(v.agent_of)
        v.decoys = {h: 0 for h in v.hosts}
        self._noise = np.random.default_rng([seed, 4242])
        self.view, self._pending = v, {}
        self._parse(obs)
        self.probe = Probe(self._cy, v.hosts)
        return v

    def _parse(self, obs):
        """Official flat vector -> alert flags. No simulator state is read here."""
        v = self.view
        v.proc_alert, v.conn_alert = set(), set()
        block = 3 * NUM_SUBNETS + 2 * MAX_HOSTS
        names = sorted(n.lower() for n in self._cy.environment_controller.state.subnet_name_to_cidr)
        for a, vec in obs.items():
            v.phase = int(vec[0])
            for k, z in enumerate(v.zones[a]):
                b = vec[1 + k * block: 1 + (k + 1) * block]
                v.blocked[z] = {names[i] for i in np.flatnonzero(b[NUM_SUBNETS:2 * NUM_SUBNETS])}
                v.comms_blocked[z] = {names[i] for i in np.flatnonzero(b[2 * NUM_SUBNETS:3 * NUM_SUBNETS])} - {z}
                slots = [h for h in self._w.hosts(a) if z in h and "router" not in h]
                p, c = b[3 * NUM_SUBNETS:3 * NUM_SUBNETS + MAX_HOSTS], b[3 * NUM_SUBNETS + MAX_HOSTS:]
                v.proc_alert |= {h for h, x in zip(slots, p) if x}
                v.conn_alert |= {h for h, x in zip(slots, c) if x}
        if self.drop or self.false:
            u = self._noise.random((len(v.hosts), 4))
            for i, h in enumerate(v.hosts):
                for j, al in enumerate((v.proc_alert, v.conn_alert)):
                    if h in al and u[i, j] < self.drop:
                        al.discard(h)
                    elif h not in al and u[i, 2 + j] < self.false:
                        al.add(h)

    def step(self, actions):
        """actions: blue agent -> (type, target). Agents that are busy are ignored."""
        v, idx = self.view, {}
        for a in self._w.possible_agents:
            if v.busy[a] > 0:
                act = ("Sleep", None)
            else:
                act = actions.get(a) or ("Sleep", None)
                if (a, act[0], act[1]) not in self._labels:
                    raise ValueError(f"invalid action {act} for {a}")
                v.busy[a] = DURATION[act[0]]
                self._pending[a] = act
            idx[a] = self._labels[a, act[0], act[1]]
        obs, rew, term, trunc, _ = self._w.step(idx)
        v.t += 1
        v.analysed, v.completed = {}, []
        for a in self._w.possible_agents:
            v.busy[a] -= 1
            if v.busy[a] > 0:
                continue
            kind, h = self._pending.pop(a)
            raw = self._w.raw.get(a, {})
            if kind == "Sleep":
                continue
            ok = True
            if kind == "Analyse":
                files = raw.get(h, {}).get("Files", [])
                v.analysed[h] = any(f.get("Density", 0) >= 0.9 for f in files)
            elif kind == "Restore":
                v.decoys[h] = 0
            elif kind == "DeployDecoy":
                ok = str(raw.get("success")) == "TRUE"
                v.decoys[h] += int(ok)
            v.completed.append((kind, h, ok))
        self._parse(obs)
        r = float(np.mean(list(rew.values()))) if rew else 0.0
        self.probe.update(r)
        self.done = v.t >= self.horizon - 1 or (term and all(term.values()))
        return v, r, self.done


STAGE = {"K": 1, "KD": 1, "S": 2, "SD": 2, "U": 3, "UD": 3, "R": 4, "RD": 4}


class Probe:
    """Ground truth for scoring. Never handed to a policy (see tests/test_no_leak.py)."""

    def __init__(self, cy, hosts):
        self._cy, self.hosts = cy, hosts
        self.reward = 0.0
        self.impacts = 0
        self.op_impacts = 0
        self.op_root = False
        self.first_op_root = None
        self.root_steps = 0
        self.op_root_steps = 0
        self.comp_steps = 0
        self.exploits = []       # (t, host, success, hit_decoy)
        self.scans = []          # (t, host)
        self.t = 0

    @property
    def _ec(self):
        return self._cy.environment_controller

    def update(self, r):
        self.t += 1
        self.reward += r
        ec = self._ec
        st = ec.state
        for a, acts in ec.action.items():
            if "red" not in a or not acts:
                continue
            act = acts[0]
            n = type(act).__name__
            obs = ec.observation[a].observations
            ok = bool(obs) and str(obs[0].data.get("success")) == "TRUE"
            if n == "Impact" and ok:
                self.impacts += 1
                self.op_impacts += st.hostname_subnet_map[act.hostname].value in OPERATIONAL
            elif n == "ExploitRemoteService":
                h = st.ip_addresses[act.ip_address]
                sub = getattr(act, "sub_action", None)
                hit = False
                if sub is not None and not ok:
                    hit = any(p.decoy_type.name == "EXPLOIT" and any(c.local_port == getattr(sub, "PORT", None) for c in p.connections)
                              for p in st.hosts[h].processes)
                self.exploits.append((self.t, h, ok, hit))
            elif n in ("AggressiveServiceDiscovery", "StealthServiceDiscovery") and ok:
                self.scans.append((self.t, st.ip_addresses[act.ip_address]))
        root = set()
        comp = set()
        for a, ss in st.sessions.items():
            if "red" not in a:
                continue
            for s in ss.values():
                if s.hostname in self.hosts:
                    comp.add(s.hostname)
                    if s.has_privileged_access():
                        root.add(s.hostname)
        op = [h for h in root if any(z in h for z in OPERATIONAL) and "server" in h]
        self.root_steps += len(root)
        self.comp_steps += len(comp)
        self.op_root_steps += len(op)
        if op and not self.op_root:
            self.op_root, self.first_op_root = True, self.t

    def attacker_beliefs(self):
        """(mapped, aware): the red agents' own internal records, per defended host."""
        ec = self._ec
        mapped = {h: 0 for h in self.hosts}
        aware = {h: 0 for h in self.hosts}
        for a, ai in ec.agent_interfaces.items():
            if "red" not in a or not ai.active:
                continue
            ag = ai.agent
            for ip, d in getattr(ag, "host_states", {}).items():
                h = d.get("hostname") or next((n for i, n in ec.state.ip_addresses.items() if str(i) == str(ip)), None)
                if h in mapped and STAGE.get(d["state"], 0) >= 2:
                    mapped[h] = 1
            for h in getattr(ag, "host_service_decoy_status", {}):
                if h in aware:
                    aware[h] = 1
        return mapped, aware

    def live(self):
        """Hosts on the current target list of an active red agent (oracle reference only)."""
        ec, out = self._ec, set()
        for a, ai in ec.agent_interfaces.items():
            if "red" in a and ai.active:
                for ip, d in getattr(ai.agent, "host_states", {}).items():
                    if d["state"] in ("K", "KD"):
                        h = d.get("hostname") or next((n for i, n in ec.state.ip_addresses.items() if str(i) == str(ip)), None)
                        if h in self.hosts:
                            out.add(h)
        return out

    def touched(self, t0, t1):
        """Hosts scanned or attacked in (t0, t1]."""
        return {e[1] for e in self.scans + self.exploits if t0 < e[0] <= t1}

    def summary(self):
        ex = self.exploits
        dfd = [e for e in ex if e[1] in self.hosts]
        return dict(reward=self.reward, impacts=self.impacts, op_impacts=self.op_impacts,
                    op_root=int(self.op_root), t_op_root=self.first_op_root or self.t,
                    op_root_steps=self.op_root_steps, root_steps=self.root_steps, comp_steps=self.comp_steps,
                    exploits=len(dfd), exploit_success=sum(e[2] for e in dfd), decoy_hits=sum(e[3] for e in dfd))
