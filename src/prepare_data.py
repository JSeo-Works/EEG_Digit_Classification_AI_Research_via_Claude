"""Convert a raw MindBigData Open DB file into per-event NumPy tensors.

The raw files store one *channel* of one trial per line:

    id <TAB> event <TAB> device <TAB> channel <TAB> code <TAB> size <TAB> v1,v2,...

A trial ("event") is the set of lines that share an ``event`` id. This script
groups lines by ``event`` (it never assumes the lines are contiguous), keeps
events that have every channel of the device, crops each channel to a fixed
length, and saves:

    X      float32 (n_events, n_channels, n_samples)
    y      int8    (n_events,)   digit code, -1 for the random-activity class
    event  int64   (n_events,)   event id
    first_id int64 (n_events,)   smallest line id of the event
    file_pos int64 (n_events,)   position of the event's first line among the device's lines
    size_min int32 (n_events,)   shortest channel length before cropping

Usage:
    python src/prepare_data.py --device EP
"""

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

DEVICES = {
    "EP": dict(zip="MindBigData-EP-v1.0.zip", n_samples=250,
               channels=["AF3", "F7", "F3", "FC5", "T7", "P7", "O1",
                         "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"]),
    "IN": dict(zip="MindBigData-IN-v1.06.zip", n_samples=248,
               channels=["AF3", "AF4", "T7", "T8", "PZ"]),
    "MU": dict(zip="MindBigData-MU-v1.0.zip", n_samples=440,
               channels=["TP9", "FP1", "FP2", "TP10"]),
    "MW": dict(zip="MindBigData-MW-v1.0.zip", n_samples=880,
               channels=["FP1"]),
}


def parse(device: str):
    cfg = DEVICES[device]
    ch_index = {c: i for i, c in enumerate(cfg["channels"])}
    n_ch, n_s = len(cfg["channels"]), cfg["n_samples"]

    events = {}  # event id -> dict
    n_lines = 0
    stats = {"lines": 0, "bad_lines": 0, "unknown_channel": 0, "duplicate_channel": 0}
    with zipfile.ZipFile(RAW / cfg["zip"]) as zf:
        name = zf.namelist()[0]
        with zf.open(name) as fh:
            for raw in io.TextIOWrapper(fh, encoding="ascii", newline="\n"):
                stats["lines"] += 1
                parts = raw.rstrip("\r\n").split("\t")
                if len(parts) != 7:
                    stats["bad_lines"] += 1
                    continue
                line_id, ev, dev, ch, code, size, data = parts
                ch = ch.upper()
                if ch not in ch_index:
                    stats["unknown_channel"] += 1
                    continue
                ev = int(ev)
                rec = events.get(ev)
                if rec is None:
                    rec = events[ev] = {
                        "code": int(code), "first_id": int(line_id),
                        "file_pos": n_lines, "chans": {}, "sizes": [],
                    }
                ci = ch_index[ch]
                if ci in rec["chans"]:
                    stats["duplicate_channel"] += 1
                    continue
                vals = np.array(data.split(","), dtype=np.float32)
                rec["chans"][ci] = vals[:n_s] if len(vals) >= n_s else vals
                rec["sizes"].append(int(size))
                rec["first_id"] = min(rec["first_id"], int(line_id))
                if int(code) != rec["code"]:
                    rec["code_conflict"] = True
                n_lines += 1

    keep = []
    drop = {"missing_channels": 0, "too_short": 0, "code_conflict": 0}
    for ev, rec in events.items():
        if rec.get("code_conflict"):
            drop["code_conflict"] += 1
        elif len(rec["chans"]) != n_ch:
            drop["missing_channels"] += 1
        elif min(len(v) for v in rec["chans"].values()) < n_s:
            drop["too_short"] += 1
        else:
            keep.append(ev)
    keep.sort(key=lambda e: events[e]["file_pos"])

    X = np.empty((len(keep), n_ch, n_s), dtype=np.float32)
    for i, ev in enumerate(keep):
        for ci, v in events[ev]["chans"].items():
            X[i, ci] = v
    out = {
        "X": X,
        "y": np.array([events[e]["code"] for e in keep], dtype=np.int8),
        "event": np.array(keep, dtype=np.int64),
        "first_id": np.array([events[e]["first_id"] for e in keep], dtype=np.int64),
        "file_pos": np.array([events[e]["file_pos"] for e in keep], dtype=np.int64),
        "size_min": np.array([min(events[e]["sizes"]) for e in keep], dtype=np.int32),
    }
    stats.update(events_total=len(events), events_kept=len(keep), dropped=drop,
                 channels=cfg["channels"], n_samples=n_s)
    return out, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=sorted(DEVICES), required=True)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    arrays, stats = parse(args.device)
    np.savez(OUT / f"{args.device}.npz", **arrays)
    (OUT / f"{args.device}_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
