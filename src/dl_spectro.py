"""Phase 2: a CNN on spectrogram images under three evaluation protocols.

Some earlier studies feed STFT spectrogram images to a CNN. Phase 1 found that
a split over per-channel rows (sibling channels of one trial on both sides)
inflates the accuracy of a nearest-neighbour model. Same CNN, three conditions:

  multi_clean   one image per trial (14 channels as image channels),
                the Phase 1 split (event-level, chronological, buffered)
  row_clean     one image per channel row, rows kept with their trial in the
                Phase 1 split; also scored per trial by averaging the 14 rows
  row_random    one image per channel row, rows shuffled at random into the
                same set sizes, so sibling channels straddle the sets (the leak)

All inside the development region; the test set is not in the cache. Fixed
settings, no tuning: the point is the comparison between protocols.
Spectrogram: STFT, 32-sample window (250 ms), step 8, log power, 17 x 28.
Scaling per (channel, frequency) uses the fit images of each condition.

Usage:
    python src/dl_spectro.py --workers 4 --minutes 110
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import multiprocessing as mp
import time
import warnings

import numpy as np
import torch
from scipy.signal import stft

import dl_data
from dataset import ROOT
from dl_train import Interrupted, bal_acc, train

P2 = ROOT / "results" / "phase2"
CKPT = ROOT / "data" / "cache" / "phase2_ckpt"
CONDITIONS = ("multi_clean", "row_clean", "row_random")
SEEDS = (1, 2, 3)
CFG = {"model": "spectro", "params": {"width": 32, "dropout": 0.3}, "lr": 1e-3, "wd": 1e-2, "aug": {}}
_DATA = {}


def spectrogram(X):
    _, _, Z = stft(X, fs=128, nperseg=32, noverlap=24, boundary=None, padded=False, axis=-1)
    return np.log(np.abs(Z) ** 2 + 1e-6).astype(np.float32)           # (..., 17, 28)


def standardize(d):
    mu = d["X_fit"].mean(axis=(0, 3), keepdims=True)
    sd = d["X_fit"].std(axis=(0, 3), keepdims=True) + 1e-6
    for p in ("fit", "stop", "val"):
        d[f"X_{p}"] = (d[f"X_{p}"] - mu) / sd
    return d


def build(base):
    S = {p: spectrogram(base[f"X_{p}"]) for p in ("fit", "stop", "val")}   # (trials, 14, 17, 28)
    y = {p: base[f"y_{p}"] for p in ("fit", "stop", "val")}
    out = {"multi_clean": standardize({**{f"X_{p}": S[p] for p in S}, **{f"y_{p}": y[p] for p in y}})}
    rows = {p: S[p].reshape(-1, 1, *S[p].shape[2:]) for p in S}         # (trials * 14, 1, 17, 28)
    ry = {p: np.repeat(y[p], S[p].shape[1]) for p in S}
    out["row_clean"] = standardize({**{f"X_{p}": rows[p] for p in rows}, **{f"y_{p}": ry[p] for p in ry}})
    Xall = np.concatenate([rows[p] for p in ("fit", "stop", "val")])
    yall = np.concatenate([ry[p] for p in ("fit", "stop", "val")])
    perm = np.random.default_rng(0).permutation(len(yall))
    a, b = len(ry["fit"]), len(ry["fit"]) + len(ry["stop"])
    parts = {"fit": perm[:a], "stop": perm[a:b], "val": perm[b:]}
    out["row_random"] = standardize({**{f"X_{p}": Xall[i] for p, i in parts.items()},
                                     **{f"y_{p}": yall[i] for p, i in parts.items()}})
    return out


def run_job(args):
    cond, seed, deadline = args
    jid = f"spec_{cond}_s{seed}"
    if time.time() > deadline:
        return jid, "not started", None
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    d = _DATA[cond]
    cfg = {**CFG, "seed": seed}
    try:
        res, pv, state = train(cfg, d, ckpt_path=CKPT / f"{jid}.pt", deadline=deadline)
    except Interrupted:
        return jid, "paused", None
    res["job"] = {"id": jid, "model": "spectro", "condition": cond}
    if cond == "row_clean":                                        # rows back to trials: average the 14 channels
        pt = pv.reshape(-1, 14, 10).mean(1)
        yt = d["y_val"].reshape(-1, 14)[:, 0]
        res["val_bal_acc_trial_vote"] = bal_acc(yt, pt.argmax(1), 10)
    for sub in ("runs", "models"):
        (P2 / sub).mkdir(parents=True, exist_ok=True)
    torch.save(state, P2 / "models" / f"{jid}.pt")
    (P2 / "runs" / f"{jid}.json").write_text(json.dumps(res))
    return jid, "done", res["val_bal_acc"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--minutes", type=float, default=110)
    args = ap.parse_args()
    deadline = time.time() + 60 * args.minutes
    todo = [(c, s) for c in CONDITIONS for s in SEEDS if not (P2 / "runs" / f"spec_{c}_s{s}.json").exists()]
    print(f"spectrogram: {len(todo)} runs to do", flush=True)
    if not todo:
        return
    _DATA.update(build(dl_data.load()))
    for c, d in _DATA.items():
        print(f"  {c}: fit {d['X_fit'].shape} stop {d['X_stop'].shape} val {d['X_val'].shape}", flush=True)
    todo.sort(key=lambda j: j[0] == "multi_clean")                # the large row conditions first
    with mp.get_context("fork").Pool(args.workers) as pool:
        for jid, status, score in pool.imap_unordered(run_job, [(c, s, deadline) for c, s in todo]):
            print(f"  {jid}: {status}" + (f" val {score:.4f}" if score is not None else ""), flush=True)


if __name__ == "__main__":
    main()
