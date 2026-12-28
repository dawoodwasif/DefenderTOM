"""CAN-Alloc: an abstract deception-allocation game (secondary environment).

NOT a reproduction of the earlier CAN-Defender simulator, and not a CAN bus model. It
keeps the parts the earlier paper documents (eight hosts, three critical, value-signal
and alert rates, 0.9 decoy absorption) and isolates one decision: which hosts carry
the B decoys during the next epoch. All parameters below are part of the protocol.

Attackers (a cognitive hierarchy):
  L0  picks targets at random and never models the defender;
  L1  keeps a belief over which hosts are valuable and attacks the best one;
  L2  also keeps a belief that a host is decoyed, and avoids hosts it suspects.

The outcome is the probability of at least one critical breach over the episode, computed
exactly from the attempts made (each unprotected attempt succeeds with a fixed chance),
which removes one source of noise from the comparison. Episodes run to the horizon.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class AllocParams:
    n: int = 8
    n_critical: int = 3
    horizon: int = 100
    epoch: int = 5
    p_high_critical: float = 0.85    # value signal
    p_high_other: float = 0.15
    p_high_decoy: float = 0.90
    absorb: float = 0.90
    alert_scan: float = 0.35         # defender sensors
    alert_exploit: float = 0.60
    false_alert: float = 0.02
    exploit_success: float = 0.10    # set on tuning seeds from the static heuristic only
    notice: float = 0.50             # chance an absorbed exploit reveals the decoy
    suspicion_decay: float = 0.98
    temperature: float = 0.15


@dataclass
class AllocView:
    t: int = 0
    horizon: int = 100
    hosts: list = field(default_factory=list)
    critical: frozenset = frozenset()
    scan_alert: set = field(default_factory=set)
    exploit_alert: set = field(default_factory=set)
    decoy_hit: set = field(default_factory=set)
    decoys: dict = field(default_factory=dict)

    def weight(self, h):
        return 1.0 if h in self.critical else 0.0


class AllocEnv:
    def __init__(self, level="L1", params=AllocParams(), budget=1, drop=0.0, false=0.0):
        self.level, self.p, self.B, self.drop, self.false = level, params, budget, drop, false

    def reset(self, seed):
        p = self.p
        # Independent streams: decoy placement never shifts the attacker's or sensors' draws.
        ss = np.random.SeedSequence([seed, 77]).spawn(4)
        self.rg_layout, self.rg_att, self.rg_out, self.rg_sense = (np.random.default_rng(s) for s in ss)
        self._noise = np.random.default_rng([seed, 4242])
        hosts = [f"h{i}" for i in range(p.n)]
        crit = self.rg_layout.choice(p.n, p.n_critical, replace=False)
        self.view = AllocView(horizon=p.horizon, hosts=hosts, critical=frozenset(hosts[i] for i in crit),
                              decoys={h: 0 for h in hosts})
        self._crit = np.isin(np.arange(p.n), crit)
        self._lo = np.zeros(p.n)          # attacker log-odds that a host is valuable
        self._sus = np.zeros(p.n)         # attacker belief that a host is decoyed
        self._scans = np.zeros(p.n)
        self._target = None
        self.survive = 1.0                # P(no critical breach so far)
        self.n_exploit = self.n_absorbed = self.n_crit = self.n_crit_covered = 0
        self.touched = []
        return self.view

    # ---- ground truth, for scoring only
    def truth(self):
        """(attraction, aware, choice): target distribution ignoring suspicion, decoy suspicion, actual target distribution."""
        return self._choice(False), self._sus.copy(), self._choice()

    def _choice(self, suspicious=True):
        p = self.p
        if self.level == "L0":
            return np.full(p.n, 1 / p.n)
        v = 1 / (1 + np.exp(-self._lo))
        if self.level == "L2" and suspicious:
            v = v * (1 - self._sus)
        q = np.exp((v - v.max()) / p.temperature)
        return q / q.sum()

    def place(self, hosts):
        assert len(set(hosts)) <= self.B
        self.view.decoys = {h: int(h in hosts) for h in self.view.hosts}

    def step(self):
        p, v = self.p, self.view
        d = np.array([v.decoys[h] for h in v.hosts], bool)
        u_att, u_out, u_sense = self.rg_att.random(4), self.rg_out.random(4), self.rg_sense.random(3 * p.n)
        scan, expl, hit = set(), set(), set()
        q = self._choice()
        # Scan until the current target has been looked at twice, then exploit it.
        if self._target is None:
            explore = np.full(p.n, 1 / p.n) if self.level == "L0" else 0.5 * q + 0.5 / p.n
            self._target = int(np.searchsorted(np.cumsum(explore), u_att[0] * (1 - 1e-9)))
            self._scans[self._target] = 0
        i = self._target
        if self._scans[i] < 2:
            self._scans[i] += 1
            ph = p.p_high_decoy if d[i] else (p.p_high_critical if self._crit[i] else p.p_high_other)
            high = u_out[0] < ph
            self._lo[i] += (1 if high else -1) * np.log(p.p_high_critical / p.p_high_other)
            self._lo[i] = np.clip(self._lo[i], -4, 4)
            if u_sense[i] < p.alert_scan:
                scan.add(v.hosts[i])
            if self._scans[i] >= 2 and self.level != "L0":
                j = int(np.searchsorted(np.cumsum(self._choice()), u_att[1] * (1 - 1e-9)))
                if j != i:                 # decided another host is a better target
                    self._target = j
                    self._scans[j] = max(self._scans[j], 1)
        else:
            self.n_exploit += 1
            if self._crit[i]:             # exact breach probability instead of one coin flip
                self.n_crit += 1
                self.n_crit_covered += bool(d[i])
                self.survive *= 1 - p.exploit_success * (1 - p.absorb * d[i])
            if d[i] and u_out[1] < p.absorb:
                self.n_absorbed += 1
                hit.add(v.hosts[i])
                if u_out[2] < p.notice:
                    self._sus[i] = 0.95
            else:
                if u_sense[p.n + i] < p.alert_exploit:
                    expl.add(v.hosts[i])
            self._target = None
        self.touched.append(v.hosts[i])
        self._sus *= p.suspicion_decay
        for k in range(p.n):
            if u_sense[2 * p.n + k] < p.false_alert:
                scan.add(v.hosts[k])
        v.t += 1
        v.scan_alert, v.exploit_alert, v.decoy_hit = scan, expl, hit
        if self.drop or self.false:
            u = self._noise.random((p.n, 4))
            for j, al in enumerate((scan, expl)):
                for k, h in enumerate(v.hosts):
                    if h in al and u[k, j] < self.drop:
                        al.discard(h)
                    elif h not in al and u[k, 2 + j] < self.false:
                        al.add(h)
        self.done = v.t >= p.horizon
        return v, self.done

    def summary(self):
        return dict(breach=1 - self.survive, exploits=self.n_exploit, absorbed=self.n_absorbed,
                    crit_exploits=self.n_crit, crit_covered=self.n_crit_covered)
