"""Checks on the first-pass result: where does the decodable signal come from?

1. Are the digits spread evenly along the recording? (labels only)
2. Validation accuracy of the same pipeline restricted to channel groups and
   to feature groups (selection redone on the training set for each subset).
3. Per-digit mean of the strongest feature on the training set.

No EEG from the test region is used; check 1 uses the labels of all digit
trials. Writes results/loop1_checks_<device>.json.

Usage:
    python src/loop1_checks.py --device EP
"""

import argparse
import json

import numpy as np
from scipy.stats import chi2_contingency
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import f_classif

from dataset import ROOT
from screen import benjamini_hochberg, drop_near_duplicates, fit_scaler, score
from split import make_split

CHANNEL_GROUPS = {
    "all 14 channels": None,
    "occipital-parietal (O1, O2, P7, P8)": ["O1", "O2", "P7", "P8"],
    "temporal (T7, T8)": ["T7", "T8"],
    "frontal (AF3, AF4, F3, F4, F7, F8, FC5, FC6)": ["AF3", "AF4", "F3", "F4", "F7", "F8", "FC5", "FC6"],
    "only F8 and FC6": ["F8", "FC6"],
    "all except F8 and FC6": ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "F4", "AF4"],
}


def lda_on_subset(Ftr, ytr, Fva, yva, cols, top_k=50):
    """Same recipe as the main pass: de-duplicate, F test, FDR, top K, LDA."""
    cols = np.asarray(cols)
    kept = cols[drop_near_duplicates(Ftr[:, cols])]
    Fstat, p = f_classif(Ftr[:, kept], ytr)
    passed = benjamini_hochberg(p)
    rank = np.argsort(-Fstat)
    chosen = kept[rank[passed[rank]][:top_k]]
    out = {"n_features": int(len(cols)), "n_passing_fdr": int(passed.sum()), "n_used": int(len(chosen))}
    if len(chosen) == 0:
        return out | {"val_bal_acc": None}
    model = LinearDiscriminantAnalysis().fit(Ftr[:, chosen], ytr)
    s, _ = score(model, Fva[:, chosen], yva)
    return out | {"val_bal_acc": s["bal_acc"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="EP")
    args = ap.parse_args()
    dev = args.device

    d = np.load(ROOT / "data" / "features" / f"{dev}_loop1.npz")
    F, y, names, groups, order = d["F"], d["y"], d["names"], d["groups"], d["order"]
    sets, _ = make_split(y, order)
    tr, va = sets["train"], sets["val"]
    scale = fit_scaler(F[tr])
    Ftr, Fva, ytr, yva = scale(F[tr]), scale(F[va]), y[tr], y[va]
    channel = np.array([n.rsplit("_", 1)[1] for n in names])

    rep = {"device": dev, "note": "Scores are on the validation set. The digit share along the recording (check 1) uses the "
                               "labels of all digit trials, test region included; no EEG from the test region is used."}

    # 1. Digit share along the recording (labels only, 20 equal segments).
    seg = np.minimum((np.argsort(np.argsort(order)) * 20) // len(y), 19)
    table = np.zeros((20, 10), int)
    np.add.at(table, (seg, y), 1)
    chi2, p_chi, dof, _ = chi2_contingency(table)
    share = table / table.sum(axis=1, keepdims=True)
    rep["digit_share_along_recording"] = {
        "chi2": float(chi2), "dof": int(dof), "p": float(p_chi),
        "min_share": float(share.min()), "max_share": float(share.max()),
    }

    # 2a. Channel groups.
    rep["channel_groups"] = {}
    for name, chans in CHANNEL_GROUPS.items():
        cols = np.arange(F.shape[1]) if chans is None else np.flatnonzero(np.isin(channel, chans))
        rep["channel_groups"][name] = lda_on_subset(Ftr, ytr, Fva, yva, cols)
        print(f"  {name:48s} {rep['channel_groups'][name]}", flush=True)

    # 2b. Feature groups (all channels).
    rep["feature_groups"] = {}
    for g in dict.fromkeys(groups):
        rep["feature_groups"][g] = lda_on_subset(Ftr, ytr, Fva, yva, np.flatnonzero(groups == g))
        print(f"  {g:48s} {rep['feature_groups'][g]}", flush=True)

    # 3. Strongest feature: per-digit mean on the training set (scaled units).
    Fstat, _ = f_classif(Ftr, ytr)
    top = int(np.nanargmax(Fstat))
    rep["strongest_feature"] = {
        "name": str(names[top]),
        "train_mean_by_digit": [float(Ftr[ytr == c, top].mean()) for c in range(10)],
        "train_sem": float(Ftr[:, top].std() / np.sqrt(len(ytr) / 10)),
    }
    print(rep["digit_share_along_recording"])
    print(rep["strongest_feature"])
    (ROOT / "results" / f"loop1_checks_{dev}.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
