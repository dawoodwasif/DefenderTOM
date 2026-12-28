"""Downloads the pinned public repositories into external/. They are not bundled because of their licences
(GT-Engage AGPL-3.0, KEEP GPL-2.0, DECEPT-RL no licence file). Nothing in them is modified.

python scripts/fetch_external.py [gt_engage decept_rl yt keep]
"""
import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "external"
REPO = {
    "gt_engage": ("CyberDataLab/GT-Engage", "3f8cfc937e9cbd7b8717d0bec68b1096dfd82fb0"),
    "decept_rl": ("ucchol/decept-rl", "7da4b098e691ccb9d0528b7ea1722d3ad93893d2"),
    "yt": ("alan-turing-institute/Rewards-in-RL-for-ACD", "b9a04b39191dbe182bd67bcee1a472fd43f92961"),
    "keep": ("cybermonic/cage-4-submission", "2afd652d80ce9d4051a07c23c2538f3dec6bb6c6"),
}

for name in sys.argv[1:] or REPO:
    repo, sha = REPO[name]
    d, mark = OUT / name, OUT / name / ".commit"
    if mark.exists() and mark.read_text().strip() == sha:
        print(name, "already at", sha[:10])
        continue
    url = f"https://codeload.github.com/{repo}/zip/{sha}"
    print("downloading", url)
    with urllib.request.urlopen(url, timeout=300) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    tmp = OUT / f"_{name}"
    shutil.rmtree(tmp, ignore_errors=True)
    z.extractall(tmp)
    if d.exists():
        shutil.rmtree(d)
    next(tmp.iterdir()).rename(d)
    tmp.rmdir()
    mark.write_text(sha + "\n")
    print(name, "ready at", sha[:10])
