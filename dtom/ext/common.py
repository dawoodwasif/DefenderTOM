"""Pieces shared by the external environments: results, protocol fingerprint, hypothesis comparison."""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = {"gte": ["common.py", "gte.py"], "decept": ["common.py", "decept.py"], "yt": ["common.py", "yt.py", "yt_env.py"]}


def ext_hash(env, llm=False):
    h = hashlib.sha256()
    names = [f"dtom/ext/{f}" for f in FILES[env]] + ["configs/external.yaml"] + (["dtom/ext/gte_llm.py"] if llm else [])
    for f in names:
        h.update(f.encode() + (ROOT / f).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


class Phi:
    """phi_t: posterior that the opponent acts on its decoy suspicion (dtom.beliefs.PhiFilter, one step per epoch).

    `like1`, `like0`: likelihood of the newest observation if it does and if it does not."""

    def __init__(self, prior=0.5, keep=1.0):
        self.l0 = self.l = math.log(prior / (1 - prior))
        self.keep = keep

    def update(self, like1, like0):
        self.l = self.keep * self.l + (1 - self.keep) * self.l0 + math.log(max(like1, 1e-9)) - math.log(max(like0, 1e-9))
        self.l = min(4.6, max(-4.6, self.l))

    @property
    def phi(self):
        return 1 / (1 + math.exp(-self.l))


def done(path, ph):
    if not Path(path).exists():
        return set()
    out = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r["protocol"] == ph:
            out.add((r["exp"], r["attacker"], r["method"], r["model"], r["seed"]))
    return out
