"""Stratified chronological split with a global buffer.

Each digit's trials are sorted by recording order and cut 70 / 15 / 15 into
train / validation / test, so every digit has the same share in every set.
Because each digit is cut at a slightly different moment, a buffer is then
enforced on the global recording order: a training trial must lie at least
``buffer`` trials before the earliest validation trial, and a validation trial
at least ``buffer`` trials before the earliest test trial. Trials that violate
this are dropped.

Usage (writes results/split_<device>.json):
    python src/split.py --device EP
"""

import argparse
import json

import numpy as np

from dataset import ROOT, load_events

FRACTIONS = (0.70, 0.15)   # train, validation; the rest is test
BUFFER = 100


def make_split(y, order, fractions=FRACTIONS, buffer=BUFFER):
    """Return index arrays (into y) for train, validation and test, plus a report."""
    y, order = np.asarray(y), np.asarray(order)
    parts = {"train": [], "val": [], "test": []}
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        idx = idx[np.argsort(order[idx], kind="stable")]
        a = int(round(fractions[0] * len(idx)))
        b = int(round((fractions[0] + fractions[1]) * len(idx)))
        parts["train"].append(idx[:a]); parts["val"].append(idx[a:b]); parts["test"].append(idx[b:])
    tr, va, te = (np.sort(np.concatenate(parts[k])) for k in ("train", "val", "test"))
    before = {"train": len(tr), "val": len(va), "test": len(te)}

    va = va[order[va] <= order[te].min() - buffer]
    tr = tr[order[tr] <= order[va].min() - buffer]
    assert order[tr].max() + buffer <= order[va].min()
    assert order[va].max() + buffer <= order[te].min()

    sets = {"train": tr, "val": va, "test": te}
    report = {
        "fractions": {"train": fractions[0], "val": fractions[1],
                      "test": round(1 - sum(fractions), 4)},
        "buffer_trials": buffer,
        "n": {k: int(len(v)) for k, v in sets.items()},
        "dropped_for_buffer": {k: int(before[k] - len(sets[k])) for k in sets},
        "per_digit": {k: np.bincount(y[v], minlength=10).tolist() for k, v in sets.items()},
        "order_range": {k: [int(order[v].min()), int(order[v].max())] for k, v in sets.items()},
        "gap_train_to_val": int(order[va].min() - order[tr].max()),
        "gap_val_to_test": int(order[te].min() - order[va].max()),
    }
    return sets, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="EP")
    args = ap.parse_args()
    data = load_events(args.device, digits_only=True)
    _, report = make_split(data["y"], data["order"])
    report["device"] = args.device
    (ROOT / "results" / f"split_{args.device}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
