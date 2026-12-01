"""Data for the "AI working alone" runs.

Writes, in the original MindBigData text format (one channel of one trial per
line, original line order, full untruncated length):

  data/free/give/MindBigData-EP.zip.000 ...   training-region digit trials only
                                               (handed to the AI-alone runs)
  data/free/score/EP_val.txt                   validation-region digit trials
                                               (kept here, used once per run to score)

Event sets are the Phase 1 split (event-level, chronological, buffered).
Test-region trials are written nowhere. data/free/ is not tracked by git.

Usage:
    python src/free_data.py
"""

import json
import zipfile

import numpy as np

from dataset import ROOT, load_events
from split import make_split

RAW = ROOT / "data" / "raw" / "MindBigData-EP-v1.0.zip"
OUT = ROOT / "data" / "free"
PART = 90 * 1024 * 1024


def main():
    d = load_events("EP", digits_only=True)
    sets, _ = make_split(d["y"], d["order"])
    train_ev = set(d["event"][sets["train"]].tolist())
    val_ev = set(d["event"][sets["val"]].tolist())
    test_ev = set(d["event"][sets["test"]].tolist())
    assert not (train_ev & val_ev) and not (train_ev & test_ev) and not (val_ev & test_ev)

    (OUT / "give").mkdir(parents=True, exist_ok=True)
    (OUT / "score").mkdir(parents=True, exist_ok=True)
    give_txt = OUT / "give" / "EP.txt"
    counts = {"train_lines": 0, "val_lines": 0, "skipped_lines": 0}
    seen = {"train": set(), "val": set()}
    with zipfile.ZipFile(RAW) as z, z.open(z.namelist()[0]) as f, \
            open(give_txt, "w") as g, open(OUT / "score" / "EP_val.txt", "w") as v:
        for raw in f:
            line = raw.decode()
            ev = int(line.split("\t", 2)[1])
            if ev in train_ev:
                g.write(line); counts["train_lines"] += 1; seen["train"].add(ev)
            elif ev in val_ev:
                v.write(line); counts["val_lines"] += 1; seen["val"].add(ev)
            else:
                counts["skipped_lines"] += 1
    assert seen["train"] == train_ev and seen["val"] == val_ev

    # Zip, then split into parts below GitHub's 100 MB limit.
    zpath = OUT / "give" / "MindBigData-EP.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.write(give_txt, arcname="EP.txt")
    give_txt.unlink()
    data = zpath.read_bytes()
    parts = []
    for i in range(0, len(data), PART):
        p = OUT / "give" / f"MindBigData-EP.zip.{i // PART:03d}"
        p.write_bytes(data[i:i + PART]); parts.append(p.name)
    zpath.unlink()
    info = {**counts, "train_events": len(train_ev), "val_events": len(val_ev), "parts": parts,
            "zip_bytes": len(data)}
    (OUT / "free_data.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
