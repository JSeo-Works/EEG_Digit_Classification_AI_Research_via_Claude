"""Re-check the leading configurations with blocked cross-validation.

The main split scores every configuration on one validation period. To see
whether the ranking holds on other periods, the development region (training +
validation) is cut into five contiguous blocks; each block is held out once,
with a 100-trial buffer on both sides, and scaling and feature selection are
redone on the remaining blocks. The test set is never indexed.

xDAWN and CSP features were fitted with the labels of the main training set, so
they are left out here: inside a held-out block they would carry its labels.
For reference, the main split is also scored with and without them.

Also writes the per-digit results of the best tuned model on validation.

Usage:
    python src/recheck.py --device EP
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import json
import time

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import confusion_matrix

from dataset import ROOT
from screen import benjamini_hochberg, drop_near_duplicates, fit_scaler
from split import BUFFER, make_split

LABEL_FITTED = ("xdawn", "csp")
EXCLUDED = ("artifact",)
KS = [50, 200, 500]


def bal_acc(y, pred, n_classes=10):
    hit = np.bincount(y[pred == y], minlength=n_classes)
    return float((hit / np.maximum(np.bincount(y, minlength=n_classes), 1)).mean())


def models():
    return {"LDA": lambda: LinearDiscriminantAnalysis(),
            "Ridge": lambda: RidgeClassifier(),
            "Logistic regression": lambda: LogisticRegression(max_iter=1000)}


def rank_features(Ftr, ytr):
    kept = drop_near_duplicates(Ftr)
    Fs, p = f_classif(Ftr[:, kept], ytr)
    passed = benjamini_hochberg(np.nan_to_num(p, nan=1.0))
    rank = np.argsort(-np.nan_to_num(Fs))
    return kept[rank[passed[rank]]]


def evaluate(F, y, tr, va):
    scale = fit_scaler(F[tr])
    Ftr, Fva = scale(F[tr]), scale(F[va])
    ranked = rank_features(Ftr, y[tr])
    out = {"n_passing_fdr": int(len(ranked))}
    for k in KS:
        cols = ranked[:k]
        for name, make in models().items():
            out[f"{name} k={k}"] = bal_acc(y[va], make().fit(Ftr[:, cols], y[tr]).predict(Fva[:, cols]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="EP")
    ap.add_argument("--blocks", type=int, default=5)
    args = ap.parse_args()
    dev = args.device
    t0 = time.time()

    d = np.load(ROOT / "data" / "features" / f"{dev}_pool.npz")
    y_all, groups, order_all = d["y"], d["groups"], d["order"]
    sets, _ = make_split(y_all, order_all)
    dev_idx = np.sort(np.concatenate([sets["train"], sets["val"]]))       # development region only
    pos = {v: i for i, v in enumerate(dev_idx)}
    tr = np.array([pos[i] for i in sets["train"]]); va = np.array([pos[i] for i in sets["val"]])
    y, order = y_all[dev_idx], order_all[dev_idx]
    with_sup = np.flatnonzero(~np.isin(groups, EXCLUDED))
    no_sup = np.flatnonzero(~np.isin(groups, EXCLUDED + LABEL_FITTED))
    F_all = d["F"][dev_idx]
    res = {"device": dev, "note": "Development region (training + validation) only. The test set was not used."}

    # Main split, with and without the label-fitted groups.
    res["main_split_with_xdawn_csp"] = evaluate(F_all[:, with_sup], y, tr, va)
    print("main split, with xDAWN/CSP:", res["main_split_with_xdawn_csp"], flush=True)
    F = F_all[:, no_sup]
    del F_all
    res["main_split_without_xdawn_csp"] = evaluate(F, y, tr, va)
    print("main split, without:", res["main_split_without_xdawn_csp"], flush=True)

    # Blocked cross-validation over the development region.
    blocks = np.array_split(np.arange(len(y)), args.blocks)               # contiguous in recording order
    folds = []
    for b, held in enumerate(blocks):
        lo, hi = order[held].min(), order[held].max()
        train = np.flatnonzero((order < lo - BUFFER) | (order > hi + BUFFER))
        scores = evaluate(F, y, train, held)
        scores |= {"block": b, "n_train": int(len(train)), "n_held_out": int(len(held))}
        folds.append(scores)
        print(f"block {b}: {scores} ({time.time() - t0:.0f}s)", flush=True)
    keys = [k for k in folds[0] if " k=" in k]
    res["blocked_cv"] = {"blocks": args.blocks, "buffer_trials": BUFFER, "folds": folds,
                         "mean": {k: float(np.mean([f[k] for f in folds])) for k in keys},
                         "sd": {k: float(np.std([f[k] for f in folds])) for k in keys}}

    # Per-digit results of the best tuned model (validation set).
    tune_path = ROOT / "results" / f"tune_{dev}.json"
    if tune_path.exists():
        from screen_all import catalogue
        from tune import space
        import optuna
        studies = [s for s in json.loads(tune_path.read_text())["studies"] if s["best_val_bal_acc"] is not None]
        best = max(studies, key=lambda s: s["best_val_bal_acc"])
        ranked = np.load(ROOT / "data" / "features" / f"{dev}_pool_ranked.npy")
        k = best["best_params"]["k"]
        d2 = np.load(ROOT / "data" / "features" / f"{dev}_pool.npz")
        Fb = d2["F"][:, ranked[:k]]
        scale = fit_scaler(Fb[sets["train"]])
        params = space(best["model"], optuna.trial.FixedTrial(best["best_params"]))
        model = catalogue()[0][best["model"]](**params).fit(scale(Fb[sets["train"]]), y_all[sets["train"]])
        pred = model.predict(scale(Fb[sets["val"]])).astype(int)
        yv = y_all[sets["val"]]
        C = confusion_matrix(yv, pred)
        res["best_tuned_model"] = {
            "model": best["model"], "params": best["best_params"], "val_bal_acc": bal_acc(yv, pred),
            "val_acc": float((pred == yv).mean()), "confusion": C.tolist(),
            "recall_by_digit": (np.diag(C) / C.sum(1)).round(4).tolist(),
            "predicted_share_by_digit": (C.sum(0) / C.sum()).round(4).tolist(),
            "features_by_group": {g: int((d2["groups"][ranked[:k]] == g).sum())
                                  for g in dict.fromkeys(d2["groups"][ranked[:k]])},
        }
        print("best tuned:", {a: b for a, b in res["best_tuned_model"].items() if a != "confusion"}, flush=True)

    res["seconds"] = round(time.time() - t0)
    (ROOT / "results" / f"recheck_{dev}.json").write_text(json.dumps(res, indent=1))
    print("blocked CV mean:", {k: round(v, 4) for k, v in res["blocked_cv"]["mean"].items()})


if __name__ == "__main__":
    main()
