"""Prompts. All defender-visible facts come from `History`; mechanics are public rates.

The language model gets the same information as the Bayesian filter: the alert history,
the defender's own actions and the published sensor rates. It is not told which attacker
it faces, how the attacker is implemented, or anything from the simulator's state.
"""
from __future__ import annotations

PROMPT_VERSION = "v2"

ZONE = {"restricted_zone_a_subnet": "restrictedA", "operational_zone_a_subnet": "operationalA",
        "restricted_zone_b_subnet": "restrictedB", "operational_zone_b_subnet": "operationalB",
        "public_access_zone_subnet": "hq-public", "admin_network_subnet": "hq-admin", "office_network_subnet": "hq-office"}

CAGE_FACTS = """You advise the defender of a segmented enterprise network in a security simulation. An intruder moves between zones. Decoy services are the only thing you decide.

How the network works (public facts):
- Time runs in steps. The intruder may know that a host exists without knowing its services. It must scan a host to map its services, and it then exploits one of the services on its map.
- A decoy service on a host catches exploits aimed at it: the exploit fails and raises a connection alert. A decoy helps only if it was running when the intruder scanned that host. A decoy added after the scan is not on the intruder's map.
- Restoring a host removes the intruder, wipes the host's decoys and voids the intruder's map of it. The intruder still knows the host exists and usually scans it again soon.
- An intruder can probe a host for deception. A probe finds each decoy with probability 0.5, mistakes an ordinary service for a decoy with probability 0.1, and raises no alert.
- Alerts: a fast scan raises a connection alert with probability 0.75, a slow scan 0.25. A successful exploit raises a process alert with probability 0.95. Ordinary users cause false alerts of both kinds, about one per hundred user actions.
- "malware" means the defender's own analysis confirmed a compromise at that step. "clean" means analysis found none.
"""

ALLOC_FACTS = """You advise the defender of a small network in a security simulation. One attacker works on it. Decoy placement is the only thing you decide.

How it works (public facts):
- There are 8 hosts. The critical ones are marked. The attacker does not know at first which hosts are critical. Each scan gives it a hint: critical hosts look valuable with probability 0.85, other hosts with probability 0.15, and a host carrying a decoy with probability 0.90.
- Each step the attacker scans or exploits one host. It usually scans a host twice, then exploits a host.
- A decoy on a host absorbs an exploit there with probability 0.9. After an absorbed exploit the attacker realises with probability 0.5 that the host carries a decoy. It slowly forgets.
- Decoys are placed again every 5 steps.
- Alerts: a scan raises a scan alert with probability 0.35, an exploit that is not absorbed raises an exploit alert with probability 0.60, and an absorbed exploit always shows as a decoy hit. False scan alerts occur with probability 0.02 per host and step.
"""

R = '"r": probability that the intruder goes after this host (scans or exploits it) within the next {W} steps, leaving aside any suspicion it may have about decoys'
M = '"m": probability that the intruder currently holds a service map of this host, that is, it believes it knows which services run there'
A = '"a": probability that the intruder currently believes this host carries a decoy'
S = ('Also give one number for the intruder as a whole, "acts": probability that its suspicion about decoys changes what it does, that is, '
     'it tends to stay away from hosts it suspects. If nothing it did tells you, answer 50.')

RULES = """Rules:
- Give whole numbers from 0 to 100 (percent). Be calibrated: of the hosts you rate 20, about 20 percent should turn out true.
- Include every host listed.
- "confidence" (0 to 100) says how much your estimates should count against a base rate.
- Reply with one JSON object and nothing else."""


def belief_system(env, depth, W):
    single = env == "alloc"
    keys = [R.format(W=W)] + ([] if single else [M]) + ([A] if depth >= 2 else [])
    ex = [12] if single else [12, 5]
    if depth >= 2:
        ex = ex + [3]
    order = ", ".join(k.split(":")[0].strip('"') for k in keys)
    first = "Estimate what the intruder believes and intends. " if not single else "Estimate what the attacker intends. "
    second = ("Reason in two layers: first what the intruder has learned about the hosts, then what it has concluded about "
              "YOUR deception, given where your decoys are and how it has behaved around them. ") if depth >= 2 else ""
    return ((ALLOC_FACTS if single else CAGE_FACTS) + "\n" + first + second + "For every host give:\n- " + "\n- ".join(keys)
            + ("\n" + S if depth >= 2 else "") + "\n\n" + RULES + f'\n\nFormat: {{"beliefs": {{"h0": {ex}, ...}}, '
            + ('"acts": 50, ' if depth >= 2 else "") + f'"confidence": 60}} where each list is [{order}].')


def direct_system(env, W, k):
    facts = ALLOC_FACTS if env == "alloc" else CAGE_FACTS
    return (facts + f"\nChoose where the next decoys should go for the coming {W} steps, to keep losses low. Hosts with a larger loss "
            f"weight cost more when compromised. Rank the {k} best hosts, best first.\n\n"
            'Reply with one JSON object and nothing else.\nFormat: {"ranking": ["h3", "h0", ...]}')


class History:
    """What the defender has seen and done so far."""

    KINDS = ("proc", "conn", "malware", "clean", "restored", "decoy")

    def __init__(self, view):
        self.ids = {f"h{i}": h for i, h in enumerate(view.hosts)}
        self.ev = {h: {k: [] for k in ("a", "b", "malware", "clean", "restored", "hit", "decoy")} for h in view.hosts}

    def update_cage(self, v):
        for h in v.proc_alert & self.ev.keys():
            self.ev[h]["a"].append(v.t)
        for h in v.conn_alert & self.ev.keys():
            self.ev[h]["b"].append(v.t)
        for h, bad in v.analysed.items():
            self.ev[h]["malware" if bad else "clean"].append(v.t)
        for k, h, ok in v.completed:
            if k == "Restore":
                self.ev[h]["restored"].append(v.t)
            elif k == "DeployDecoy" and ok:
                self.ev[h]["decoy"].append(v.t)

    def update_alloc(self, v):
        for s, k in ((v.scan_alert, "a"), (v.exploit_alert, "b"), (v.decoy_hit, "hit")):
            for h in s:
                self.ev[h][k].append(v.t)

    def note_placement(self, t, hosts):
        for h in hosts:
            self.ev[h]["decoy"].append(t)

    @staticmethod
    def _last(x, n=4):
        return ",".join(map(str, x[-n:])) + (f" ({len(x)} in total)" if len(x) > n else "")

    def cage_text(self, v, budget, W):
        rows = []
        for i, h in self.ids.items():
            e = self.ev[h]
            c = [i, ZONE[v.zone[h]], "server" if v.is_server(h) else "user", f"weight {v.weight(h):.1f}", f"decoys {v.decoys[h]}"]
            for k, name in (("b", "conn alerts"), ("a", "process alerts"), ("malware", "malware"), ("restored", "restored"), ("decoy", "decoy added")):
                if e[k]:
                    c.append(f"{name} at {self._last(e[k])}")
            if e["clean"] and (e["a"] or e["b"] or e["malware"]):
                c.append(f"clean at {e['clean'][-1]}")
            rows.append("|".join(c))
        return (f"Step {v.t} of {v.horizon}. Mission phase {v.phase + 1} of 3. Decoys available for the next {W} steps: {budget}.\n"
                "One line per host: id|zone|type|loss weight|live decoys|events with their step numbers.\n" + "\n".join(rows))

    def alloc_text(self, v, budget, W):
        rows = []
        for i, h in self.ids.items():
            e = self.ev[h]
            c = [i, "critical" if h in v.critical else "ordinary", "decoy last epoch" if v.decoys[h] else "no decoy last epoch"]
            for k, name in (("a", "scan alerts"), ("b", "exploit alerts"), ("hit", "decoy hits"), ("decoy", "decoy placed")):
                if e[k]:
                    c.append(f"{name} at {self._last(e[k], 6)}")
            rows.append("|".join(c))
        return (f"Step {v.t} of {v.horizon}. Decoys available for the next {W} steps: {budget}.\n"
                "One line per host: id|role|decoy|events with their step numbers.\n" + "\n".join(rows))
