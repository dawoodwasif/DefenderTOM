"""Shared response playbook. Every method uses this same layer, unchanged.

Methods differ only in where decoys go, so any difference in outcome comes from the
deception decision. The playbook is a rule-based SOC response:
  1. follow the public mission communication policy at the zone firewalls;
  2. confirm alerts with Analyse, and Restore hosts where malware is confirmed;
  3. spend idle time sweeping hosts, most valuable and longest-unchecked first.
"""
from __future__ import annotations


class Containment:
    def __init__(self, view, firewall=True, sweep=True):
        self.firewall, self.sweep = firewall, sweep
        self.queue = {a: {} for a in view.zones}      # host -> priority
        self.restore = {a: [] for a in view.zones}
        self.last_check = {h: -999 for h in view.hosts}
        self.pending = set()

    def observe(self, v):
        for h in v.proc_alert:
            if h in v.agent_of:
                self.queue[v.agent_of[h]][h] = 2 + v.weight(h) / 100
        for h in v.conn_alert:
            if h in v.agent_of:
                q = self.queue[v.agent_of[h]]
                q[h] = max(q.get(h, 0), 1 + v.weight(h) / 100)
        for h, bad in v.analysed.items():
            self.last_check[h] = v.t
            self.queue[v.agent_of[h]].pop(h, None)
            if bad and h not in self.restore[v.agent_of[h]]:
                self.restore[v.agent_of[h]].append(h)

    def urgent(self, v, a):
        """Containment work that outranks deception."""
        if self.firewall:
            for z in v.zones[a]:
                for s in sorted(v.comms_blocked[z] - v.blocked[z]):
                    return ("Block", (z, s))
                for s in sorted(v.blocked[z] - v.comms_blocked[z]):
                    return ("Allow", (z, s))
        if self.restore[a]:
            self.restore[a].sort(key=lambda h: -v.weight(h))
            return ("Restore", self.restore[a].pop(0))
        q = self.queue[a]
        if q:
            h = max(sorted(q), key=q.get)
            if q[h] >= 2:
                q.pop(h)
                return ("Analyse", h)
        return None

    def background(self, v, a):
        q = self.queue[a]
        if q:
            h = max(sorted(q), key=q.get)
            q.pop(h)
            return ("Analyse", h)
        if self.sweep:
            hs = [h for h in v.hosts if v.agent_of[h] == a]
            h = max(hs, key=lambda x: (v.t - self.last_check[x]) * v.weight(x))
            self.last_check[h] = v.t
            return ("Analyse", h)
        return ("Sleep", None)
