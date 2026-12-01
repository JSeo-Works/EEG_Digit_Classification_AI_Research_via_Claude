"""Check how events are ordered in a processed MindBigData file.

Reports whether file order, line ids and event ids agree, how labels follow one
another (are digits recorded in runs or in a fixed cycle?), and how slow signal
statistics drift along the file. Writes results/order_<device>.json and a plot.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", required=True)
    args = ap.parse_args()
    d = np.load(ROOT / "data" / "processed" / f"{args.device}.npz")
    order = np.argsort(d["file_pos"])
    y = d["y"][order].astype(int)
    ev, fid = d["event"][order], d["first_id"][order]
    X = d["X"][order]

    rep = {"n_events": int(len(y))}
    rep["spearman_filepos_vs_first_id"] = float(spearmanr(np.arange(len(y)), fid)[0])
    rep["spearman_filepos_vs_event"] = float(spearmanr(np.arange(len(y)), ev)[0])
    rep["event_monotonic_frac"] = float((np.diff(ev) > 0).mean())

    # Label sequence structure.
    same = (y[1:] == y[:-1]).mean()
    p = np.bincount(y + 1) / len(y)
    rep["p_next_label_same"] = float(same)
    rep["p_same_if_independent"] = float((p ** 2).sum())
    nxt = {}
    for a in range(-1, 10):
        m = y[:-1] == a
        if m.sum():
            nxt[str(a)] = np.bincount(y[1:][m] + 1, minlength=11).tolist()
    rep["transition_counts_from_label"] = nxt  # index 0 = label -1
    runs = np.diff(np.flatnonzero(np.r_[True, y[1:] != y[:-1], True]))
    rep["label_run_length_mean"] = float(runs.mean())
    rep["label_run_length_max"] = int(runs.max())

    # Slow drift: per-event log variance and DC offset (before any filtering).
    logvar = np.log(X.var(axis=2).mean(axis=1) + 1e-9)
    dc = X.mean(axis=2).mean(axis=1)
    win = max(50, len(y) // 200)
    smooth = lambda v: np.convolve(v, np.ones(win) / win, mode="valid")
    lag = lambda v, k: float(np.corrcoef(v[:-k], v[k:])[0, 1])
    rep["logvar_autocorr_lag1_10_100"] = [lag(logvar, k) for k in (1, 10, 100)]
    rep["dc_autocorr_lag1_10_100"] = [lag(dc, k) for k in (1, 10, 100)]

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / f"order_{args.device}.json").write_text(json.dumps(rep, indent=1))

    fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    ax[0].plot(fid, lw=0.8); ax[0].set_ylabel("first line id")
    ax[1].plot(smooth(logvar), lw=0.8); ax[1].set_ylabel("log variance\n(moving avg)")
    ax[2].plot(smooth(dc), lw=0.8); ax[2].set_ylabel("DC offset\n(moving avg)")
    ax[2].set_xlabel("event index in file order")
    fig.suptitle(f"MindBigData {args.device}: ordering and slow drift")
    fig.tight_layout()
    fig.savefig(out / f"order_{args.device}.png", dpi=110)
    print(json.dumps({k: v for k, v in rep.items() if k != "transition_counts_from_label"}, indent=1))


if __name__ == "__main__":
    main()
