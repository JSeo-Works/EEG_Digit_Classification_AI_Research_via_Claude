"""Analysis of the full pool: selection, group map, K sweep, forward selection
over groups, and the frequency and time "discovery" curves.

Feature selection and scaling are fitted on the training set only. Scores are
on the validation set; the test set is never indexed.

Writes results/pool_analysis_<device>.json and three figures.

Usage:
    python src/analyze_pool.py --device EP
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import time

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression

import plotstyle
from dataset import CHANNELS, ROOT
from screen import benjamini_hochberg, chance_threshold, drop_near_duplicates, fit_scaler
from split import make_split

SEED = 0
K_GRID = [50, 100, 200, 500, 1000]
EXCLUDED_FROM_POOL = ("artifact",)
CHANNEL_SETS = {
    "EP": {"Occipital-parietal": ["O1", "O2", "P7", "P8"],
           "Frontal": ["AF3", "AF4", "F3", "F4", "F7", "F8", "FC5", "FC6"]},
    "IN": {"Parietal (Pz)": ["PZ"], "Frontal": ["AF3", "AF4"]},
    "MU": {"Temporal": ["TP9", "TP10"], "Frontal": ["FP1", "FP2"]},
    "MW": {},
}


def bal_acc(y, pred, n_classes=10):
    hit = np.bincount(y[pred == y], minlength=n_classes)
    return float((hit / np.bincount(y, minlength=n_classes)).mean())


def select(Ftr, ytr, cols):
    """De-duplicate, F test, FDR; return columns ranked by effect size and the pass count."""
    cols = np.asarray(cols)
    if len(cols) == 0:
        return cols, cols, np.zeros(0)
    kept = cols[drop_near_duplicates(Ftr[:, cols])]
    Fstat, p = f_classif(Ftr[:, kept], ytr)
    Fstat = np.nan_to_num(Fstat)
    passed = benjamini_hochberg(np.nan_to_num(p, nan=1.0))
    rank = np.argsort(-Fstat)
    return kept[rank[passed[rank]]], kept, Fstat


def lda_score(Ftr, ytr, Fva, yva, cols):
    if len(cols) == 0:
        return None
    m = LinearDiscriminantAnalysis().fit(Ftr[:, cols], ytr)
    return bal_acc(yva, m.predict(Fva[:, cols]))


def curve(Ftr, ytr, Fva, yva, col_sets, n_perm, rng):
    """LDA validation accuracy per column set, plus a max-statistic permutation threshold.

    For each permutation the training labels are shuffled and the best accuracy
    over all column sets is recorded; the 95th percentile of those maxima is a
    threshold that already accounts for having looked at every set.
    """
    real = [lda_score(Ftr, ytr, Fva, yva, c) for c in col_sets]
    maxima = []
    for _ in range(n_perm):
        yp = rng.permutation(ytr)
        maxima.append(max(lda_score(Ftr, yp, Fva, yva, c) for c in col_sets if len(c)))
    return real, float(np.percentile(maxima, 95)) if maxima else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="EP")
    ap.add_argument("--perms", type=int, default=200)
    ap.add_argument("--plot-only", action="store_true", help="redraw the figures from the saved result")
    args = ap.parse_args()
    dev, chans = args.device, CHANNELS[args.device]
    plt = plotstyle.apply()
    if args.plot_only:
        draw(json.loads((ROOT / "results" / f"pool_analysis_{dev}.json").read_text()), plt)
        return
    rng = np.random.default_rng(SEED)
    t0 = time.time()

    d = np.load(ROOT / "data" / "features" / f"{dev}_pool.npz")
    F, y, names, groups = d["F"], d["y"], d["names"], d["groups"]
    sets, split_report = make_split(y, d["order"])
    tr, va = sets["train"], sets["val"]                     # test is not touched
    scale = fit_scaler(F[tr])
    Ftr, Fva, ytr, yva = scale(F[tr]), scale(F[va]), y[tr], y[va]
    del F
    group_names = list(dict.fromkeys(groups))
    pool_cols = np.flatnonzero(~np.isin(groups, EXCLUDED_FROM_POOL))

    res = {"device": dev, "split": split_report, "n_val": int(len(yva)),
           "note": "Validation set only. The test set was not used.",
           "significance_threshold_p05": float(chance_threshold(len(yva))),
           "significance_threshold_p05_three_candidates": float(chance_threshold(len(yva), alpha=0.05 / 3))}

    # --- Selection over the whole pool ----------------------------------------
    ranked, kept, Fstat = select(Ftr, ytr, pool_cols)
    df_w = len(ytr) - 10
    eta2 = Fstat * 9 / (Fstat * 9 + df_w)
    order = np.argsort(-Fstat)
    res["selection"] = {
        "n_pool": int(len(pool_cols)), "n_after_duplicate_removal": int(len(kept)),
        "n_passing_fdr_q05": int(len(ranked)), "eta_squared_top": float(eta2.max()) if len(eta2) else None,
        "by_group": {g: {"extracted": int((groups == g).sum()),
                         "after_duplicate_removal": int((groups[kept] == g).sum()),
                         "passing_fdr": int((groups[ranked] == g).sum())}
                     for g in group_names if g not in EXCLUDED_FROM_POOL},
        "top_30": [{"feature": str(names[kept][j]), "F": float(Fstat[j]), "eta2": float(eta2[j])} for j in order[:30]],
    }
    print("selection:", {k: v for k, v in res["selection"].items() if k not in ("by_group", "top_30")}, flush=True)
    if len(ranked) == 0:
        # Nothing passes the FDR. Still report what a model gets from the best-ranked
        # and from all features, so "no signal" comes with a number.
        top = kept[order[:50]]
        res["without_fdr"] = {"lda_top50_by_F_val_bal_acc": lda_score(Ftr, ytr, Fva, yva, top),
                              "lda_all_features_val_bal_acc": lda_score(Ftr, ytr, Fva, yva, kept),
                              "n_all_features": int(len(kept))}
        print("without FDR:", res["without_fdr"], flush=True)
    np.save(ROOT / "data" / "features" / f"{dev}_pool_ranked.npy", ranked)

    # --- Group map: each group on its own --------------------------------------
    res["group_map"] = {}
    for g in group_names:
        cols, _, _ = select(Ftr, ytr, np.flatnonzero(groups == g))
        use = cols[:50]
        entry = {"n_features": int((groups == g).sum()), "n_passing_fdr": int(len(cols)), "n_used": int(len(use)),
                 "lda_val_bal_acc": lda_score(Ftr, ytr, Fva, yva, use)}
        if len(use):
            lr = LogisticRegression(max_iter=1000).fit(Ftr[:, use], ytr)
            entry["logreg_val_bal_acc"] = bal_acc(yva, lr.predict(Fva[:, use]))
            entry["lda_train_bal_acc"] = bal_acc(ytr, LinearDiscriminantAnalysis().fit(Ftr[:, use], ytr).predict(Ftr[:, use]))
        res["group_map"][g] = entry
        print(f"  group {g:10s} {entry}", flush=True)

    # --- K sweep on the global ranking -----------------------------------------
    res["k_sweep"] = []
    ks = [k for k in K_GRID if k < len(ranked)] + ([len(ranked)] if len(ranked) else [])
    for k in ks:
        cols = ranked[:k]
        row = {"k": int(k)}
        for name, model in (("LDA", LinearDiscriminantAnalysis()),
                            ("Logistic regression", LogisticRegression(max_iter=1000)),
                            ("LightGBM", LGBMClassifier(n_jobs=1, random_state=SEED, verbose=-1))):
            if name == "Logistic regression" and k > 500:
                continue                      # too slow at this size; LDA tracks it closely below 500
            model.fit(Ftr[:, cols], ytr)
            row[name] = {"val": bal_acc(yva, model.predict(Fva[:, cols])),
                         "train": bal_acc(ytr, model.predict(Ftr[:, cols]))}
        res["k_sweep"].append(row)
        print("  k sweep", row, flush=True)

    # --- Forward selection over groups ------------------------------------------
    # LDA on the 100 best-ranked features (global ranking) that belong to the chosen groups.
    ranked_group = groups[ranked]
    cands = [g for g in group_names if g not in EXCLUDED_FROM_POOL and (ranked_group == g).any()]
    chosen, history, best = [], [], 0.0
    while cands:
        trial = {}
        for g in cands:
            cols = ranked[np.isin(ranked_group, chosen + [g])]
            trial[g] = lda_score(Ftr, ytr, Fva, yva, cols[:100]) or 0.0
        g_best = max(trial, key=trial.get)
        if trial[g_best] <= best + 0.001:
            break
        best = trial[g_best]
        chosen.append(g_best); cands.remove(g_best)
        history.append({"added": g_best, "val_bal_acc": best})
        print("  forward", history[-1], flush=True)
    res["forward_selection"] = history
    (ROOT / "results" / f"pool_analysis_{dev}.json").write_text(json.dumps(res, indent=1))

    # --- Discovery curves with max-statistic permutation thresholds ------------
    channel = np.array([n.rsplit("_", 1)[1] for n in names])
    ch_sets = {"All channels": chans} | CHANNEL_SETS[dev]

    def cols_for(group, label, members):
        return np.flatnonzero((groups == group) & np.isin(channel, members)
                              & np.array([n.split("_")[1] == label for n in names]))

    curves = {}
    for key, group in (("frequency", "psd2"), ("time", "erpfine")):
        labels = list(dict.fromkeys(n.split("_")[1] for n in names[groups == group]))
        col_sets, index = [], []
        for cs_name, members in ch_sets.items():
            for lab in labels:
                col_sets.append(cols_for(group, lab, members)); index.append((cs_name, lab))
        real, thr = curve(Ftr, ytr, Fva, yva, col_sets, args.perms, rng)
        curves[key] = {"labels": labels, "threshold_max_stat_p05": thr, "permutations": args.perms,
                       "series": {cs: [real[i] for i, (c, _) in enumerate(index) if c == cs] for cs in ch_sets}}
        print(f"  curve {key}: threshold {thr:.4f} ({time.time() - t0:.0f}s)", flush=True)
    res["curves"] = curves

    # --- Control: artifact indices only ----------------------------------------
    art, _, _ = select(Ftr, ytr, np.flatnonzero(groups == "artifact"))
    res["artifact_only"] = {"n_passing_fdr": int(len(art)), "lda_val_bal_acc": lda_score(Ftr, ytr, Fva, yva, art[:50])}

    res["seconds"] = round(time.time() - t0)
    (ROOT / "results" / f"pool_analysis_{dev}.json").write_text(json.dumps(res, indent=1))
    draw(res, plt)
    print(json.dumps({"artifact_only": res["artifact_only"], "forward": history, "seconds": res["seconds"]}, indent=1))


def draw(res, plt):
    dev, out = res["device"], ROOT / "results"

    # Figure 1: group map.
    gm = {g: v for g, v in res["group_map"].items() if v["lda_val_bal_acc"] is not None}
    if gm:                      # no figure when no group has a selected feature
        order = sorted(gm, key=lambda g: gm[g]["lda_val_bal_acc"])
        vals = [gm[g]["lda_val_bal_acc"] * 100 for g in order]
        fig, ax = plt.subplots(figsize=(8, 0.33 * len(order) + 1.5))
        ax.barh(order, vals, color=plotstyle.SERIES[0], height=0.62)
        ax.axvline(10, color=plotstyle.TEXT_SECONDARY, lw=1, ls="--")
        for i, v in enumerate(vals):
            ax.text(v + 0.2, i, f"{v:.1f}", va="center", ha="left", color=plotstyle.TEXT, fontsize=9,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
        ax.text(10.15, len(order) - 0.45, "chance", color=plotstyle.TEXT_SECONDARY, fontsize=9, va="bottom")
        ax.set_xlim(0, max(max(vals), 10) + 1.5)          # bars start at zero
        ax.set_ylim(-0.7, len(order) + 0.3)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Validation balanced accuracy (%), LDA on up to 50 selected features")
        ax.set_title(f"{dev}: how much each feature group decodes on its own")
        fig.savefig(out / f"pool_groups_{dev}.png"); plt.close(fig)

    # Figures 2 and 3: discovery curves.
    for key, xlabel, title, fname in (
            ("frequency", "Frequency bin (Hz)", "which frequencies carry digit information", "pool_frequency"),
            ("time", "Time from trial start (ms)", "when the signal carries digit information", "pool_time")):
        cv = res["curves"][key]
        if key == "frequency":
            x = np.array([float(l.split("-")[0]) + 1 for l in cv["labels"]])
        else:
            x = np.array([float(l.replace("ms", "")) for l in cv["labels"]])
        fig, ax = plt.subplots(figsize=(9, 4.2))
        ends = []
        for i, (name, vals) in enumerate(cv["series"].items()):
            v = np.array([np.nan if a is None else a * 100 for a in vals])
            ax.plot(x, v, color=plotstyle.SERIES[i], marker="o", markersize=4)
            ends.append([v[-1], name, plotstyle.SERIES[i]])
        ends.sort()
        span = ax.get_ylim()[1] - ax.get_ylim()[0]
        for a, b in zip(ends[:-1], ends[1:]):
            if b[0] - a[0] < 0.06 * span:
                b[0] = a[0] + 0.06 * span
        for yv, name, color in ends:
            ax.text(x[-1] + (x[-1] - x[0]) * 0.02, yv, name, color=plotstyle.TEXT, va="center", fontsize=9,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1}, zorder=4)
        ax.axhline(10, color=plotstyle.TEXT_SECONDARY, lw=1, ls="--")
        thr = cv["threshold_max_stat_p05"] * 100
        ax.axhline(thr, color=plotstyle.TEXT_SECONDARY, lw=1, ls=":")
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, max(hi, thr + 0.08 * (hi - lo)))      # room for the threshold label
        right = x[-1] + (x[-1] - x[0]) * 0.26
        ax.set_xlim(x[0] - (x[-1] - x[0]) * 0.02, right)
        ax.text(right, 10, "chance ", color=plotstyle.TEXT_SECONDARY, fontsize=8, va="bottom", ha="right")
        ax.text(right, thr, "p < 0.05 ", color=plotstyle.TEXT_SECONDARY, fontsize=8, va="bottom", ha="right")
        ax.set_xlabel(xlabel); ax.set_ylabel("Validation balanced accuracy (%)")
        ax.set_title(f"{dev}: {title}")
        fig.text(0.125, -0.05, "Each point: LDA on that bin alone. Dotted line: level a point exceeds by chance "
                 "with p < 0.05 when all points are considered together.", fontsize=8, color=plotstyle.TEXT_SECONDARY)
        fig.savefig(out / f"{fname}_{dev}.png"); plt.close(fig)


if __name__ == "__main__":
    main()
