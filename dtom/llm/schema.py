"""Parsing and validation of model output."""
import json
import re

from ..beliefs import Belief, clip


class Malformed(ValueError):
    pass


def extract_json(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"```(?:json)?", "", text)
    dec, best = json.JSONDecoder(), None
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = dec.raw_decode(text[m.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and ("beliefs" in obj or "ranking" in obj):
            best = obj                    # last complete answer wins
    if best is None:
        raise Malformed("no JSON object with the required key")
    return best


def _pct(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not 0 <= x <= 100:
        raise Malformed(f"probability {x!r} is not a number from 0 to 100")
    return clip(x / 100)


def parse_beliefs(text, ids, depth, single, prior):
    """ids: prompt id -> host. Every host must be present; nothing is silently imputed."""
    o = extract_json(text)
    b = o.get("beliefs")
    if not isinstance(b, dict):
        raise Malformed("'beliefs' must be an object")
    want = (1 if single else 2) + (1 if depth >= 2 else 0)
    r, m, a = {}, {}, {}
    missing = [i for i in ids if i not in b]
    if missing:
        raise Malformed(f"{len(missing)} hosts missing, for example {missing[:5]}")
    for i, h in ids.items():
        row = b[i]
        if not isinstance(row, list) or len(row) != want:
            raise Malformed(f"{i} must be a list of {want} numbers")
        x = [_pct(v) for v in row]
        r[h] = x[0]
        m[h] = 0.0 if single else x[1]
        a[h] = x[-1] if depth >= 2 else 0.0
    est = Belief(r, m, a, _pct(o.get("confidence", 100)), prior)
    if depth >= 2:
        if "acts" not in o:
            raise Malformed('"acts" is missing')
        est.acts = _pct(o["acts"])
    return est


def parse_ranking(text, ids, k):
    o = extract_json(text)
    r = o.get("ranking")
    if not isinstance(r, list) or not r:
        raise Malformed("'ranking' must be a non-empty list")
    out = []
    for i in r:
        if i not in ids:
            raise Malformed(f"unknown host {i!r}")
        if ids[i] not in out:
            out.append(ids[i])
    return out
