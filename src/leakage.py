"""Side analysis: reproduce common evaluation leaks and measure the inflation.

Everything here runs inside the development region (training + validation
trials). The test set is never indexed.

Each leaky protocol is paired with its clean counterpart, same data and model:
  A. row-level split      one channel of one trial is a sample; a random split
                          puts sibling channels of a trial on both sides
  B. random trial split   whole trials, shuffled, no buffer between sets
  C. global fitting       feature selection and scaling fitted on all trials
                          (validation labels included) before the split
  D. label-based cleaning keep only trials that correlate with their own class
                          template, computed on all trials

Writes results/leakage_<device>.json and a figure.

Usage:
    python src/leakage.py --device EP
"""

import argparse
import json
import time

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.neighbors import KNeighborsClassifier

import plotstyle
from dataset import CHANNELS, ROOT
from screen import benjamini_hochberg, drop_near_duplicates, fit_scaler
from split import make_split

SEED = 0
EXCLUDED_GROUPS = ("artifact", "ts", "fbts", "csp", "xdawn")   # fitted on the main training set; left out here
CLEANING_CHANNELS = {"EP": ["T7", "P7", "P8", "T8"]}


def bal_acc(y, pred, n_classes=10):
    hit = np.bincount(y[pred == y], minlength=n_classes)
    return float((hit / np.maximum(np.bincount(y, minlength=n_classes), 1)).mean())


def pipeline(F, y, fit_idx, select_idx, tr, va, top_k=50):
    """Scale on ``fit_idx``, select on ``select_idx``, train LDA on ``tr``, score on ``va``."""
    scale = fit_scaler(F[fit_idx])
    Fs = scale(F[select_idx])
    kept = drop_near_duplicates(Fs)
    Fstat, p = f_classif(Fs[:, kept], y[select_idx])
    passed = benjamini_hochberg(np.nan_to_num(p, nan=1.0))
    rank = np.argsort(-np.nan_to_num(Fstat))
    cols = kept[rank[passed[rank]][:top_k]]
    if len(cols) == 0:
        cols = kept[rank[:top_k]]
    m = LinearDiscriminantAnalysis().fit(scale(F[tr])[:, cols], y[tr])
    return bal_acc(y[va], m.predict(scale(F[va])[:, cols]))


def random_split(y, n_train, n_val, rng):
    perm = rng.permutation(len(y))
    return np.sort(perm[:n_train]), np.sort(perm[n_train:n_train + n_val])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="EP")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--only-d", action="store_true", help="recompute only part D and keep the saved A-C results")
    args = ap.parse_args()
    dev, chans = args.device, CHANNELS[args.device]
    plt = plotstyle.apply()
    t0 = time.time()

    d = np.load(ROOT / "data" / "features" / f"{dev}_pool.npz")
    y_all, names, groups = d["y"], d["names"], d["groups"]
    sets, _ = make_split(y_all, d["order"])
    dev_idx = np.sort(np.concatenate([sets["train"], sets["val"]]))      # development region only
    pos = {v: i for i, v in enumerate(dev_idx)}
    tr = np.array([pos[i] for i in sets["train"]]); va = np.array([pos[i] for i in sets["val"]])
    y = y_all[dev_idx]
    keep_cols = np.flatnonzero(~np.isin(groups, EXCLUDED_GROUPS))
    F = d["F"][dev_idx][:, keep_cols]
    channel = np.array([n.rsplit("_", 1)[1] for n in names])
    erp = d["F"][dev_idx][:, groups == "erpfine"]                         # (events, bins * channels)
    erp_ch = channel[groups == "erpfine"]
    del d
    res = {"device": dev, "n_train": int(len(tr)), "n_val": int(len(va)),
           "note": "Development region (training + validation) only. The test set was not used."}
    everything = np.arange(len(y))
    rng = np.random.default_rng(SEED)
    if args.only_d:
        res = json.loads((ROOT / "results" / f"leakage_{dev}.json").read_text())
        del F

    if not args.only_d:
        # --- B and C: event-level protocols on the label-free pool -----------------
        clean = pipeline(F, y, tr, tr, tr, va)
        res["clean_chronological"] = clean
        print(f"clean chronological: {clean:.4f} ({time.time() - t0:.0f}s)", flush=True)

        res["C_global_fitting"] = {
            "leaky_selection_and_scaling_on_all_trials": pipeline(F, y, everything, everything, tr, va), "clean": clean}
        print("C:", res["C_global_fitting"], flush=True)

        b_scores, bc_scores = [], []
        for s in range(args.seeds):
            rtr, rva = random_split(y, len(tr), len(va), rng)
            b_scores.append(pipeline(F, y, rtr, rtr, rtr, rva))
            bc_scores.append(pipeline(F, y, everything, everything, rtr, rva))
            print(f"  seed {s}: random split {b_scores[-1]:.4f}, random split + global fitting {bc_scores[-1]:.4f}", flush=True)
        res["B_random_event_split"] = {"leaky_mean": float(np.mean(b_scores)), "leaky_sd": float(np.std(b_scores)),
                                       "leaky_runs": b_scores, "clean": clean}
        res["B_plus_C"] = {"leaky_mean": float(np.mean(bc_scores)), "leaky_sd": float(np.std(bc_scores)),
                           "leaky_runs": bc_scores, "clean": clean}
        del F

        # --- A: one channel of one trial as a sample --------------------------------
        n_ch = len(chans)
        n_bins = erp.shape[1] // n_ch
        wave = erp.reshape(len(y), n_bins, n_ch).transpose(0, 2, 1)           # (events, channels, bins)
        sub = np.sort(rng.choice(len(y), min(20000, len(y)), replace=False))  # keeps kNN affordable
        rows = wave[sub].reshape(-1, n_bins)
        rows = (rows - rows.mean(1, keepdims=True)) / (rows.std(1, keepdims=True) + 1e-9)
        row_y = np.repeat(y[sub], n_ch)
        row_event = np.repeat(np.arange(len(sub)), n_ch)
        n_ev_tr = int(0.82 * len(sub))                                        # about the train share of the main split
        models = {"LDA": lambda: LinearDiscriminantAnalysis(),
                  "kNN (k=1)": lambda: KNeighborsClassifier(n_neighbors=1, algorithm="brute", n_jobs=4),
                  "Random forest": lambda: RandomForestClassifier(n_jobs=4, random_state=SEED)}
        res["A_row_level_split"] = {"n_events_used": int(len(sub)), "features": f"{n_bins}-point waveform of one channel",
                                    "models": {}}
        perm = rng.permutation(len(row_y))
        leak_tr, leak_va = perm[: n_ev_tr * n_ch], perm[n_ev_tr * n_ch:]
        clean_tr = np.flatnonzero(row_event < n_ev_tr)                        # by trial, in recording order
        clean_va = np.flatnonzero(row_event >= n_ev_tr + 30)                  # buffer: 30 sampled trials, about 80 in the recording
        for name, make in models.items():
            leak = bal_acc(row_y[leak_va], make().fit(rows[leak_tr], row_y[leak_tr]).predict(rows[leak_va]))
            ok = bal_acc(row_y[clean_va], make().fit(rows[clean_tr], row_y[clean_tr]).predict(rows[clean_va]))
            res["A_row_level_split"]["models"][name] = {"leaky_random_rows": leak, "clean_split_by_trial": ok}
            print(f"A {name}: leaky {leak:.4f} clean {ok:.4f} ({time.time() - t0:.0f}s)", flush=True)

    # --- D: label-based sample cleaning ------------------------------------------
    res["D_label_based_cleaning"] = {}
    for label, members in (("4 channels (T7, P7, P8, T8)", CLEANING_CHANNELS.get(dev, chans[:4])), ("all channels", chans)):
        V = erp[:, np.isin(erp_ch, members)].astype(np.float64)
        V = (V - V.mean(1, keepdims=True)) / (V.std(1, keepdims=True) + 1e-9)

        def own_class_r(templates, idx):
            return (V[idx] * templates[y[idx]]).mean(1)

        def templates_from(idx):
            T = np.stack([V[idx][y[idx] == c].mean(0) for c in range(10)])
            return (T - T.mean(1, keepdims=True)) / (T.std(1, keepdims=True) + 1e-9)

        rows_out = []
        base = bal_acc(y[va], LinearDiscriminantAnalysis().fit(V[tr], y[tr]).predict(V[va]))
        T_all, T_tr = templates_from(everything), templates_from(tr)
        for thr in (0.0, 0.05, 0.1, 0.2, 0.3, 0.4):
            # Leaky: templates from every trial; training and evaluation trials both filtered by their label.
            keep = own_class_r(T_all, everything) > thr
            ktr, kva = tr[keep[tr]], va[keep[va]]
            leaky = bal_acc(y[kva], LinearDiscriminantAnalysis().fit(V[ktr], y[ktr]).predict(V[kva])) if len(kva) > 50 else None
            # Clean: templates and filtering from training trials only; every validation trial is scored.
            ctr = tr[own_class_r(T_tr, tr) > thr]
            cleaned = bal_acc(y[va], LinearDiscriminantAnalysis().fit(V[ctr], y[ctr]).predict(V[va])) if len(ctr) > 500 else None
            rows_out.append({"threshold_r": thr, "leaky": leaky, "kept_fraction": float(keep.mean()),
                             "kept_val_trials": int(len(kva)), "clean_train_only_filter": cleaned})
            print(f"D {label} thr {thr}: leaky {leaky} (kept {keep.mean():.3f}) clean {cleaned}", flush=True)
        res["D_label_based_cleaning"][label] = {"no_cleaning": base, "by_threshold": rows_out}

    res["seconds"] = round(time.time() - t0)
    (ROOT / "results" / f"leakage_{dev}.json").write_text(json.dumps(res, indent=1))
    draw(res, plt)


def draw(res, plt):
    """Clean vs leaky accuracy for each protocol, as paired horizontal bars."""
    dev = res["device"]
    a = res["A_row_level_split"]["models"]
    best_a = max(a, key=lambda m: a[m]["leaky_random_rows"])
    d4 = res["D_label_based_cleaning"]
    d_key = next(iter(d4))
    d_row = max((r for r in d4[d_key]["by_threshold"] if r["leaky"] is not None), key=lambda r: r["leaky"])
    items = [
        (f"D. Label-based cleaning\n(r > {d_row['threshold_r']}, {d_key};\n{d_row['kept_val_trials']:,} of {res['n_val']:,} trials kept)",
         d_row["clean_train_only_filter"], d_row["leaky"]),
        (f"A. Row-level split\n({best_a}, single-channel samples)", a[best_a]["clean_split_by_trial"], a[best_a]["leaky_random_rows"]),
        ("B + C. Random split and\nglobal feature selection", res["B_plus_C"]["clean"], res["B_plus_C"]["leaky_mean"]),
        ("C. Feature selection and\nscaling on all trials", res["C_global_fitting"]["clean"], res["C_global_fitting"]["leaky_selection_and_scaling_on_all_trials"]),
        ("B. Random split by trial\n(no buffer)", res["B_random_event_split"]["clean"], res["B_random_event_split"]["leaky_mean"]),
    ]
    items.sort(key=lambda t: t[2])
    fig, ax = plt.subplots(figsize=(9, 0.95 * len(items) + 1.2))
    yy = np.arange(len(items))
    for i, (_, clean, leaky) in enumerate(items):
        ax.barh(i + 0.19, leaky * 100, height=0.34, color=plotstyle.SERIES[1])
        ax.barh(i - 0.19, clean * 100, height=0.34, color=plotstyle.SERIES[0])
        ax.text(leaky * 100 + 0.6, i + 0.19, f"{leaky * 100:.1f}", va="center", fontsize=9, color=plotstyle.TEXT)
        ax.text(clean * 100 + 0.6, i - 0.19, f"{clean * 100:.1f}", va="center", fontsize=9, color=plotstyle.TEXT)
    ax.set_yticks(yy, [t[0] for t in items])
    ax.axvline(10, color=plotstyle.TEXT_SECONDARY, lw=1, ls="--")
    ax.text(10.3, len(items) - 0.45, "chance", color=plotstyle.TEXT_SECONDARY, fontsize=9)
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=plotstyle.SERIES[1], label="Leaky protocol"),
                       Patch(color=plotstyle.SERIES[0], label="Clean counterpart")], loc="lower right")
    ax.set_xlim(0, max(t[2] for t in items) * 100 * 1.12)
    ax.set_xlabel("Validation balanced accuracy (%)")
    ax.set_title(f"{dev}: the same data and model, scored with and without a leak")
    fig.savefig(ROOT / "results" / f"leakage_{dev}.png"); plt.close(fig)


if __name__ == "__main__":
    main()
