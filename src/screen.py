"""First small pass: train-only feature selection, then
default-parameter models scored on the validation set.

Everything that looks at labels is fitted on the training set only:
  - clipping limits (0.5 / 99.5 percentiles) and robust scaling (median, IQR)
  - removal of near-duplicate features (|r| > 0.98)
  - ANOVA F test per feature, Benjamini-Hochberg FDR, ranking by effect size
The test set is never indexed in this script.

Writes results/loop1_<device>.json and results/loop1_<device>.png.

Usage:
    python src/screen.py --device EP
"""

import argparse
import json
import time

import numpy as np
from lightgbm import LGBMClassifier
from scipy.stats import norm
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier

import plotstyle
from dataset import ROOT
from split import make_split

K_GRID = [50, 100, 200, 500]
SEED = 0


def models():
    """The five algorithms of the first pass, all with default parameters."""
    return {
        "LDA": LinearDiscriminantAnalysis(),
        "Logistic regression": LogisticRegression(max_iter=1000),
        "Random forest": RandomForestClassifier(n_jobs=4, random_state=SEED),
        "LightGBM": LGBMClassifier(n_jobs=4, random_state=SEED, verbose=-1),
        "kNN": KNeighborsClassifier(n_jobs=4),
    }


def fit_scaler(F_train):
    lo, hi = np.percentile(F_train, [0.5, 99.5], axis=0)
    clipped = np.clip(F_train, lo, hi)
    med = np.median(clipped, axis=0)
    q1, q3 = np.percentile(clipped, [25, 75], axis=0)
    iqr = np.where(q3 - q1 > 0, q3 - q1, 1.0)
    return lambda F: ((np.clip(F, lo, hi) - med) / iqr).astype(np.float32)


def drop_near_duplicates(F_train, threshold=0.98):
    """Keep a feature only if it is not almost identical to an earlier kept one."""
    if F_train.shape[1] < 2:
        return np.arange(F_train.shape[1])
    r = np.abs(np.corrcoef(F_train, rowvar=False))
    r = np.nan_to_num(r, nan=1.0)            # constant features count as duplicates
    keep = []
    for j in range(r.shape[0]):
        if not keep or r[j, keep].max() <= threshold:
            keep.append(j)
    return np.array(keep)


def benjamini_hochberg(p, q=0.05):
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    passed = np.zeros(len(p), bool)
    below = np.flatnonzero(ranked <= q)
    if len(below):
        passed[order[: below.max() + 1]] = True
    return passed


def chance_threshold(n, n_classes=10, alpha=0.05):
    p = 1 / n_classes
    return p + norm.ppf(1 - alpha) * np.sqrt(p * (1 - p) / n)


def score(model, F, y):
    pred = model.predict(F)
    return {"acc": float((pred == y).mean()),
            "bal_acc": float(balanced_accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro"))}, pred


def plot(result, plt):
    """Validation accuracy by model and feature set, with direct labels."""
    runs, dev = result["runs"], result["device"]
    fs_names = list(dict.fromkeys(r["features"] for r in runs))
    m_names = list(dict.fromkeys(r["model"] for r in runs))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(fs_names))
    ends = []
    for i, m in enumerate(m_names):
        vals = [next(r["val"]["bal_acc"] for r in runs if r["model"] == m and r["features"] == f) * 100
                for f in fs_names]
        ax.plot(x, vals, marker="o", markersize=6, color=plotstyle.SERIES[i])
        ends.append([vals[-1], m, plotstyle.SERIES[i]])
    # Direct labels at the line ends, nudged apart where two lines end close together.
    ends.sort()
    for a, b in zip(ends[:-1], ends[1:]):
        if b[0] - a[0] < 0.25:
            b[0] = a[0] + 0.25
    for yv, m, color in ends:
        ax.plot(x[-1] + 0.12, yv, marker="o", markersize=5, color=color, clip_on=False)
        ax.text(x[-1] + 0.2, yv, m, va="center", ha="left", color=plotstyle.TEXT, fontsize=9)
    ax.axhline(10, color=plotstyle.TEXT_SECONDARY, lw=1, ls="--")
    ax.text(x[0] - 0.25, 10.12, "chance 10%", va="bottom", ha="left", color=plotstyle.TEXT_SECONDARY, fontsize=9)
    ax.set_xticks(x, [f.replace(" (", "\n(") for f in fs_names])
    ax.set_xlim(-0.3, x[-1] + 1.1)
    ax.set_ylim(9.5, None)
    ax.set_xlabel("Features used (selected on the training set)")
    ax.set_ylabel("Validation balanced accuracy (%)")
    ax.set_title(f"{dev}: 10-class digit decoding, default-parameter models")
    fig.savefig(ROOT / "results" / f"loop1_{dev}.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="EP")
    ap.add_argument("--plot-only", action="store_true", help="redraw the figure from the saved result")
    args = ap.parse_args()
    dev = args.device
    plt = plotstyle.apply()
    if args.plot_only:
        plot(json.loads((ROOT / "results" / f"loop1_{dev}.json").read_text()), plt)
        return

    d = np.load(ROOT / "data" / "features" / f"{dev}_loop1.npz")
    F, y, names, groups = d["F"], d["y"], d["names"], d["groups"]
    sets, split_report = make_split(y, d["order"])
    tr, va = sets["train"], sets["val"]          # the test set is not touched here

    scale = fit_scaler(F[tr])
    Ftr, Fva = scale(F[tr]), scale(F[va])
    ytr, yva = y[tr], y[va]

    # --- Feature selection on the training set -----------------------------------
    kept = drop_near_duplicates(Ftr)
    Fstat, p = f_classif(Ftr[:, kept], ytr)
    passed = benjamini_hochberg(p)
    df_b, df_w = 9, len(ytr) - 10
    eta2 = Fstat * df_b / (Fstat * df_b + df_w)
    rank = np.argsort(-Fstat)                    # indices into `kept`
    rank_passed = rank[passed[rank]]

    selection = {
        "n_features_extracted": int(F.shape[1]),
        "n_after_duplicate_removal": int(len(kept)),
        "n_passing_fdr_q05": int(passed.sum()),
        "by_group": {g: {"extracted": int((groups == g).sum()),
                         "after_duplicate_removal": int((groups[kept] == g).sum()),
                         "passing_fdr": int((groups[kept][passed] == g).sum())}
                     for g in dict.fromkeys(groups)},
        "eta_squared_top": float(eta2.max()),
        "eta_squared_median_of_passing": float(np.median(eta2[passed])) if passed.any() else None,
        "top_20": [{"feature": str(names[kept][j]), "F": float(Fstat[j]), "eta2": float(eta2[j])}
                   for j in rank[:20]],
    }
    print(json.dumps({k: v for k, v in selection.items() if k != "top_20"}, indent=1), flush=True)

    feature_sets = {}
    for k in K_GRID:
        if k < len(rank_passed):
            feature_sets[f"top {k}"] = kept[rank_passed[:k]]
    feature_sets[f"all FDR-passing ({len(rank_passed)})"] = kept[rank_passed]
    feature_sets[f"no selection ({len(kept)})"] = kept

    # --- Default models, scored on validation ------------------------------------
    runs, best = [], None
    for fs_name, cols in feature_sets.items():
        for m_name, model in models().items():
            t0 = time.time()
            model.fit(Ftr[:, cols], ytr)
            tr_score, _ = score(model, Ftr[:, cols], ytr)
            va_score, pred = score(model, Fva[:, cols], yva)
            run = {"features": fs_name, "n_features": int(len(cols)), "model": m_name,
                   "train": tr_score, "val": va_score, "seconds": round(time.time() - t0, 1)}
            runs.append(run)
            print(f"  {fs_name:28s} {m_name:20s} train {tr_score['bal_acc']:.3f} "
                  f"val {va_score['bal_acc']:.3f} ({run['seconds']}s)", flush=True)
            if best is None or va_score["bal_acc"] > best[0]["val"]["bal_acc"]:
                best = (run, cols, pred)

    # Control: the best configuration again, with training labels shuffled.
    best_run, best_cols, best_pred = best
    rng = np.random.default_rng(SEED)
    control = models()[best_run["model"]].fit(Ftr[:, best_cols], rng.permutation(ytr))
    control_score, _ = score(control, Fva[:, best_cols], yva)

    result = {
        "device": dev, "split": split_report, "selection": selection, "runs": runs,
        "best": {"features": best_run["features"], "model": best_run["model"], "val": best_run["val"],
                 "confusion": confusion_matrix(yva, best_pred).tolist()},
        "shuffled_label_control_val": control_score,
        "chance": 0.1,
        "significance_threshold_p05": float(chance_threshold(len(yva))),
        "significance_threshold_p05_three_candidates": float(chance_threshold(len(yva), alpha=0.05 / 3)),
        "note": "Validation set only. The test set was not used.",
    }
    (ROOT / "results" / f"loop1_{dev}.json").write_text(json.dumps(result, indent=1))

    plot(result, plt)

    print(json.dumps({k: result[k] for k in ("best", "shuffled_label_control_val",
                                              "significance_threshold_p05_three_candidates")}
                     | {"best": {k: v for k, v in result["best"].items() if k != "confusion"}}, indent=1))


if __name__ == "__main__":
    main()
