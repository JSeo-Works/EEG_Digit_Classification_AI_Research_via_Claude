"""Phase 2: collect the results, apply the decision rule, and run the analyses
that only need trained models (per-digit results, occlusion, ensemble).

Validation set only; the test set is not in the Phase 2 cache.

Writes results/phase2/summary_EP.json and figures results/phase2/*.png.

Usage:
    python src/dl_analyze.py
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import json

import numpy as np
import torch

import dl_data
import plotstyle
from dataset import ROOT
from dl_models import build
from dl_runs import DESIGNED, EIGHT_DIGITS, MODELS, P2, SEEDS, best_setting, candidates, cfg_from, make_data, seed_summary
from dl_train import bal_acc, predict_proba

PHASE1_BEST = 0.18831258064479572          # LDA, shrinkage 0.016, top 500 features (results/tune_EP.json)
MARGIN = 0.010
NAMES = {"eegnet": "EEGNet", "tcnet": "EEG-TCNet", "shallow": "ShallowConvNet", "conformer": "Conformer (reduced)",
         "jtnet": "JTNet (designed here)", "tapnet": "TAPNet (designed here)"}
ABLATION_MIN = 0.005                        # fixed in advance: all 5 pairs one way and mean difference >= 0.5 pt
WINDOW = 16                                 # occlusion window, samples (125 ms)


def runs(prefix):
    return [json.loads(f.read_text()) for f in sorted((P2 / "runs").glob(f"{prefix}*.json"))]


def stats(vals):
    v = np.asarray(vals, float)
    return {"mean": float(v.mean()), "sd": float(v.std()), "min": float(v.min()), "max": float(v.max()), "n": int(len(v))}


def search_part():
    out = {}
    for m in MODELS:
        f = P2 / f"search_{m}.json"
        if f.exists():
            s = json.loads(f.read_text())
            out[m] = {"states": s["states"], "best_val": s["ranked"][0]["val_bal_acc"] if s["ranked"] else None,
                      "top3": s["ranked"][:3]}
    return out


def jitter_part():
    """JTNet search: completed trials grouped by the allowed jitter (one seed each)."""
    f = P2 / "search_jtnet.json"
    if not f.exists():
        return None
    groups = {}
    for r in json.loads(f.read_text())["ranked"]:
        groups.setdefault(r["params"]["jitter_ms"], []).append(r["val_bal_acc"])
    return {str(k): {"n_complete": len(v), "best": max(v), "mean": float(np.mean(v))} for k, v in sorted(groups.items())}


def ablation_part():
    """Paired seeds: designed model at its best setting vs the same with its idea switched off."""
    out = {}
    for m in DESIGNED:
        pairs = []
        for r in runs(f"abl_{m}_"):
            full = P2 / "runs" / (r["job"]["id"].replace("abl_", "seed_", 1) + ".json")
            if full.exists():
                pairs.append((json.loads(full.read_text())["val_bal_acc"], r["val_bal_acc"], r["cfg"]["params"]))
        if not pairs:
            continue
        # "with" is the seed run at the best setting. dl_runs.py switches JTNet's jitter ON for the ablation
        # if the best setting has none; that case did not occur (the best setting has 30 ms).
        d = np.array([a - b for a, b, _ in pairs])
        same_way = bool((d > 0).all() or (d < 0).all())
        effect = same_way and abs(d.mean()) >= ABLATION_MIN and len(d) == len(SEEDS)
        out[m] = {"switched_off": {k: pairs[0][2][k] for k in ("jitter_ms", "readout") if k in pairs[0][2]},
                  "with_idea": stats([a for a, _, _ in pairs]), "without_idea": stats([b for _, b, _ in pairs]),
                  "diff_mean_pt": round(100 * float(d.mean()), 2), "pairs_idea_better": int((d > 0).sum()),
                  "n_pairs": int(len(d)),
                  "verdict": ("idea helps" if d.mean() > 0 else "idea hurts") if effect else "not distinguishable"}
    return out


def load_models(m, t, variant, n_classes=10):
    base = dl_data.load()
    params = next(p for mm, tt, p in candidates() if (mm, tt) == (m, t))
    out = []
    for s in SEEDS:
        jid = {"full": f"seed_{m}_t{t:03d}_s{s}"}.get(variant, f"ctl_{variant}_{m}_t{t:03d}_s{s}")
        f = P2 / "models" / f"{jid}.pt"
        if not f.exists():
            continue
        cfg = cfg_from(m, params, s)
        d = make_data(variant, s, base)
        net = build(m, d["X_val"].shape[1], d["X_val"].shape[2], n_classes, **cfg["params"])
        net.load_state_dict(torch.load(f, weights_only=True))
        out.append(net)
    return out


def occlusion(nets, X, y):
    base = [bal_acc(y, predict_proba(n, X).argmax(1), 10) for n in nets]
    T, C = X.shape[2], X.shape[1]
    time_drop, chan_drop = [], []
    for a in range(0, T, WINDOW):
        Xo = X.copy(); Xo[:, :, a:a + WINDOW] = 0
        time_drop.append(float(np.mean([b - bal_acc(y, predict_proba(n, Xo).argmax(1), 10) for n, b in zip(nets, base)])))
    for c in range(C):
        Xo = X.copy(); Xo[:, c] = 0
        chan_drop.append(float(np.mean([b - bal_acc(y, predict_proba(n, Xo).argmax(1), 10) for n, b in zip(nets, base)])))
    return {"window_ms": WINDOW * 1000 / 128, "baseline": float(np.mean(base)),
            "time_start_ms": [a * 1000 / 128 for a in range(0, T, WINDOW)], "time_drop": time_drop,
            "channels": list(dl_data.CH), "channel_drop": chan_drop}


def phase1_val_proba():
    """Validation probabilities of the Phase 1 best model, refitted exactly as in recheck.py."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from screen import fit_scaler
    from split import make_split
    d = np.load(ROOT / "data" / "features" / "EP_pool.npz")
    ranked = np.load(ROOT / "data" / "features" / "EP_pool_ranked.npy")
    sets, _ = make_split(d["y"], d["order"])
    F = d["F"][:, ranked[:500]]
    scale = fit_scaler(F[sets["train"]])
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=0.016079470964203296)
    lda.fit(scale(F[sets["train"]]), d["y"][sets["train"]])
    return lda.predict_proba(scale(F[sets["val"]])), d["y"][sets["val"]], d["order"][sets["val"]]


def main():
    res = {"note": "Validation set only. The test set is not in the Phase 2 cache.",
           "phase1_best_val": PHASE1_BEST, "search": search_part()}
    summ = seed_summary()
    res["seeds"] = [{"model": m, "trial": t, **v} for (m, t), v in sorted(summ.items(), key=lambda kv: -kv[1]["mean"])]
    if not summ:
        (P2 / "summary_EP.json").write_text(json.dumps(res, indent=1)); return
    m, t, params = best_setting()
    best = summ[(m, t)]
    res["best_setting"] = {"model": m, "trial": t, "params": params, **best}
    res["decision"] = {
        "rule": "5-seed mean >= Phase 1 best + 1.0 pt and lowest seed >= Phase 1 best",
        "deep_learning_better": bool(best["mean"] >= PHASE1_BEST + MARGIN and best["min"] >= PHASE1_BEST),
        "difference_pt": round(100 * (best["mean"] - PHASE1_BEST), 2)}
    per_model = {}
    for mm in MODELS:
        rows = [(k, v) for k, v in summ.items() if k[0] == mm and v["n"] == len(SEEDS)]
        if rows:
            (_, tt), v = max(rows, key=lambda kv: kv[1]["mean"])
            per_model[mm] = {"trial": tt, **v}
    res["best_per_model"] = per_model
    # Selection optimism: search score (seed 0, the one that won the search) vs mean over fresh seeds.
    ranked = {mm: json.loads((P2 / f"search_{mm}.json").read_text())["ranked"]
              for mm in MODELS if (P2 / f"search_{mm}.json").exists()}
    search_score = {(mm, r["trial"]): r["val_bal_acc"] for mm, rr in ranked.items() for r in rr[:3]}
    gaps = {(mm, tt): round(100 * (summ[(mm, tt)]["mean"] - v), 2) for (mm, tt), v in search_score.items()
            if (mm, tt) in summ and summ[(mm, tt)]["n"] == len(SEEDS)}
    tops = [g for (mm, tt), g in gaps.items() if tt == ranked[mm][0]["trial"]]
    res["selection_optimism_pt"] = {"per_setting": {f"{mm}_t{tt:03d}": g for (mm, tt), g in gaps.items()},
                                    "mean_all": round(float(np.mean(list(gaps.values()))), 2),
                                    "mean_search_winners": round(float(np.mean(tops)), 2)}
    res["jtnet_jitter_search"] = jitter_part()
    res["ablation"] = ablation_part()

    for name, prefix in (("variants", "var_"), ("controls", "ctl_")):
        groups = {}
        for r in runs(prefix):
            groups.setdefault(r["job"]["variant"], []).append(r["val_bal_acc"])
        res[name] = {v: stats(x) for v, x in groups.items()}
    if "full" not in res["variants"]:
        res["variants"]["full"] = {k: best[k] for k in ("mean", "sd", "min", "n")}
    if "eight" in res["controls"]:
        res["controls"]["eight"]["chance"] = 1 / len(EIGHT_DIGITS)

    # Per-digit results and probabilities of the best setting.
    base = dl_data.load()
    yv = base["y_val"]
    probs = [np.load(P2 / "probs" / f"seed_{m}_t{t:03d}_s{s}.npy").astype(np.float32) for s in SEEDS
             if (P2 / "probs" / f"seed_{m}_t{t:03d}_s{s}.npy").exists()]
    recalls = [np.diag(C) / C.sum(1) for C in
               (np.bincount(yv * 10 + p.argmax(1), minlength=100).reshape(10, 10) for p in probs)]
    res["best_recall_by_digit"] = {"mean": np.mean(recalls, 0).round(4).tolist(), "sd": np.std(recalls, 0).round(4).tolist()}
    p_cnn = np.mean(probs, 0)
    res["best_confusion_seed_ensemble"] = np.bincount(yv * 10 + p_cnn.argmax(1), minlength=100).reshape(10, 10).tolist()
    res["seed_ensemble_val_bal_acc"] = bal_acc(yv, p_cnn.argmax(1), 10)

    # Phase 1 + Phase 2: equal-weight average of class probabilities (fixed, not tuned).
    p_lda, y_lda, order_lda = phase1_val_proba()
    assert np.array_equal(y_lda, yv) and np.array_equal(order_lda, base["order_val"])
    res["ensemble"] = {"phase1_lda": bal_acc(yv, p_lda.argmax(1), 10),
                       "phase2_seed_mean": res["seed_ensemble_val_bal_acc"],
                       "average_of_both": bal_acc(yv, (p_lda + p_cnn).argmax(1), 10),
                       "agreement": float((p_lda.argmax(1) == p_cnn.argmax(1)).mean()),
                       "prob_correlation": float(np.corrcoef(p_lda.ravel(), p_cnn.ravel())[0, 1])}
    rec = lambda p: (np.diag(C := np.bincount(yv * 10 + p.argmax(1), minlength=100).reshape(10, 10)) / C.sum(1)).round(4).tolist()
    res["recall_by_digit"] = {"phase1_lda": rec(p_lda), "phase2_seed_ensemble": rec(p_cnn),
                              "average_of_both": rec(p_lda + p_cnn)}

    nets = load_models(m, t, "full")
    if nets:
        res["occlusion"] = occlusion(nets, base["X_val"], yv)

    # Spectrogram reproduction.
    spec = {}
    for r in runs("spec_"):
        c = r["job"]["condition"]
        spec.setdefault(c, {"val": [], "trial_vote": []})
        spec[c]["val"].append(r["val_bal_acc"])
        if "val_bal_acc_trial_vote" in r:
            spec[c]["trial_vote"].append(r["val_bal_acc_trial_vote"])
    res["spectrogram"] = {c: {"per_sample": stats(v["val"]), **({"per_trial_vote": stats(v["trial_vote"])}
                                                              if v["trial_vote"] else {})} for c, v in spec.items()}

    (P2 / "summary_EP.json").write_text(json.dumps(res, indent=1))
    figures(res, m, t)
    print(json.dumps({k: res[k] for k in ("best_setting", "decision", "ablation", "variants", "controls", "ensemble")
                      if k in res}, indent=1))


def figures(res, m, t):
    plt = plotstyle.apply()
    S, N = plotstyle.SERIES, plotstyle.NEUTRAL

    # 1. Model comparison: best setting of each model (5 seeds) against Phase 1.
    pm = res["best_per_model"]
    labels = [NAMES[k] for k in pm] + ["Phase 1 LDA"]
    means = [100 * v["mean"] for v in pm.values()] + [100 * PHASE1_BEST]
    sds = [100 * v["sd"] for v in pm.values()] + [0]          # the LDA is one deterministic fit: no spread
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(labels) + 1.2))
    y = np.arange(len(labels))[::-1]
    ax.barh(y, means, color=[S[2] if k in DESIGNED else S[0] for k in pm] + [N], height=0.6)
    ax.errorbar(means[:-1], y[:-1], xerr=sds[:-1], fmt="none", ecolor="black", lw=1, capsize=3)
    for yi, mu, sd in zip(y, means, sds):
        ax.text(mu + sd + 0.4, yi, f"{mu:.1f}%", va="center", fontsize=9, color=plotstyle.TEXT)
    ax.axvline(10, color=plotstyle.TEXT_SECONDARY, lw=1, ls=":")
    ax.text(10.1, y[0] + 0.45, "chance 10%", fontsize=8, color=plotstyle.TEXT_SECONDARY)
    ax.set_yticks(y, labels); ax.set_xlim(0, max(means) + 5); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Validation balanced accuracy (%), mean ± SD over 5 seeds")
    ax.set_title("Deep learning vs the Phase 1 linear model (EPOC, 10 digits)")
    fig.text(0.01, 0.005, "Blue: published architectures (re-implemented here).  Green: designed in this project.",
             ha="left", va="bottom", fontsize=8, color=plotstyle.TEXT_SECONDARY)
    fig.subplots_adjust(bottom=0.2)
    fig.savefig(P2 / "models_EP.png"); plt.close(fig)

    # 2. Inputs and controls of the best setting.
    rows = [("All 14 channels", res["variants"].get("full")),
            ("250–1,250 ms only", res["variants"].get("window")),
            ("Occipito-temporal 6 ch", res["variants"].get("occtemp")),
            ("Frontal 8 ch", res["variants"].get("frontal")),
            ("10 ch, no eye proxies", res["controls"].get("ten_raw")),
            ("10 ch, eye proxies regressed out", res["controls"].get("ocular")),
            ("Shuffled training labels", res["controls"].get("shuffle"))]
    rows = [(a, b) for a, b in rows if b]
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(rows) + 1.2))
    y = np.arange(len(rows))[::-1]
    col = [S[1] if "regressed" in a else (N if "Shuffled" in a else S[0]) for a, _ in rows]
    ax.barh(y, [100 * b["mean"] for _, b in rows], xerr=[100 * b["sd"] for _, b in rows], color=col, height=0.6,
            error_kw={"lw": 1, "capsize": 3})
    for yi, (_, b) in zip(y, rows):
        ax.text(100 * (b["mean"] + b["sd"]) + 0.4, yi, f"{100 * b['mean']:.1f}%", va="center", fontsize=9,
                color=plotstyle.TEXT)
    ax.axvline(10, color=plotstyle.TEXT_SECONDARY, lw=1, ls=":")
    ax.set_yticks(y, [a for a, _ in rows]); ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 100 * max(b["mean"] + b["sd"] for _, b in rows) + 5)
    ax.set_xlabel("Validation balanced accuracy (%), mean ± SD over seeds")
    ax.set_title(f"What the best model ({NAMES[m].split(' (')[0]}) needs")
    fig.savefig(P2 / "inputs_controls_EP.png"); plt.close(fig)

    # 3. Occlusion over time, next to the Phase 1 time curve (two panels, one axis each).
    if "occlusion" in res:
        oc = res["occlusion"]
        p1 = json.loads((ROOT / "results" / "pool_analysis_EP.json").read_text())["curves"]["time"]
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
        x = np.array(oc["time_start_ms"]) + oc["window_ms"] / 2
        a1.plot(x, 100 * np.array(oc["time_drop"]), color=S[0], marker="o", ms=4)
        a1.axhline(0, color=plotstyle.TEXT_SECONDARY, lw=1)
        a1.set_ylabel("Accuracy drop (pt)")
        a1.set_title(f"{NAMES[m].split(' (')[0]}: accuracy lost when 125 ms is blanked")
        xs = np.arange(len(p1["labels"])) * 62.5 + 31.25
        a2.plot(xs, 100 * np.array(p1["series"]["All channels"]), color=S[1], marker="o", ms=4)
        a2.axhline(100 * p1["threshold_max_stat_p05"], color=plotstyle.TEXT_SECONDARY, lw=1, ls=":")
        a2.text(xs[-1] + 62.5, 100 * p1["threshold_max_stat_p05"], "p < 0.05", fontsize=8, va="bottom", ha="right",
                color=plotstyle.TEXT_SECONDARY)
        a2.set_ylabel("Accuracy (%)"); a2.set_xlabel("Time from trial start (ms)")
        a2.set_title("Phase 1: accuracy from one 62.5 ms bin of the waveform")
        fig.savefig(P2 / "occlusion_time_EP.png"); plt.close(fig)

    # 4. Spectrogram reproduction.
    sp = res.get("spectrogram", {})
    if sp:
        rows = [("Per-trial image, split by trial", sp.get("multi_clean", {}).get("per_sample")),
                ("Per-channel image, split by trial", sp.get("row_clean", {}).get("per_sample")),
                ("  same, 14 channels averaged per trial", sp.get("row_clean", {}).get("per_trial_vote")),
                ("Per-channel image, random split (leaky)", sp.get("row_random", {}).get("per_sample"))]
        rows = [(a, b) for a, b in rows if b]
        fig, ax = plt.subplots(figsize=(7, 0.5 * len(rows) + 1.2))
        y = np.arange(len(rows))[::-1]
        ax.barh(y, [100 * b["mean"] for _, b in rows], xerr=[100 * b["sd"] for _, b in rows], height=0.6,
                color=[S[3] if "leaky" in a else S[0] for a, _ in rows], error_kw={"lw": 1, "capsize": 3})
        for yi, (_, b) in zip(y, rows):
            ax.text(100 * (b["mean"] + b["sd"]) + 0.4, yi, f"{100 * b['mean']:.1f}%", va="center", fontsize=9, color=plotstyle.TEXT)
        ax.axvline(10, color=plotstyle.TEXT_SECONDARY, lw=1, ls=":")
        ax.set_yticks(y, [a for a, _ in rows]); ax.grid(axis="y", visible=False)
        ax.set_xlim(0, 100 * max(b["mean"] for _, b in rows) + 6)
        ax.set_xlabel("Validation balanced accuracy (%), mean ± SD over 3 seeds")
        ax.set_title("Spectrogram CNN by input and split (chance 10%)")
        fig.savefig(P2 / "spectrogram_EP.png"); plt.close(fig)

    # 5. Recall by digit: Phase 1 LDA vs the best setting (5-seed mean).
    if "recall_by_digit" in res:
        r1 = 100 * np.array(res["recall_by_digit"]["phase1_lda"])
        r2 = 100 * np.array(res["best_recall_by_digit"]["mean"])
        e2 = 100 * np.array(res["best_recall_by_digit"]["sd"])
        fig, ax = plt.subplots(figsize=(7, 3.4))
        x = np.arange(10); w = 0.38
        ax.bar(x - w / 2 - 0.01, r1, w, color=N, label="Phase 1 LDA")
        ax.bar(x + w / 2 + 0.01, r2, w, yerr=e2, color=S[0], label=f"{NAMES[m]} (mean ± SD of 5 seeds)",
               error_kw={"lw": 1, "capsize": 2})
        ax.axhline(10, color=plotstyle.TEXT_SECONDARY, lw=1, ls=":")
        ax.set_xticks(x, [str(i) for i in x]); ax.set_xlabel("Digit"); ax.set_ylabel("Recall (%)")
        ax.grid(axis="x", visible=False); ax.legend(loc="upper left", fontsize=8)
        ax.set_title("Recall by digit (validation, chance 10%)")
        fig.savefig(P2 / "recall_by_digit_EP.png"); plt.close(fig)

    # 6. Learning curves of the best setting.
    rs = [r for r in runs(f"seed_{m}_t{t:03d}_s")]
    if rs:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.2))
        for i, r in enumerate(rs):
            h = r["history"]; e = [x["epoch"] for x in h]
            a1.plot(e, [x["train_loss"] for x in h], color=S[0], alpha=0.6, lw=1.5)
            a2.plot(e, [100 * x["stop_bal_acc"] for x in h], color=S[1], alpha=0.6, lw=1.5,
                    label="stop split" if i == 0 else None)
            a2.plot(e, [100 * x["val_bal_acc"] for x in h], color=S[0], alpha=0.6, lw=1.5,
                    label="validation" if i == 0 else None)
            a2.axvline(r["best_epoch"], color=N, lw=0.8, ls=":")
        a1.set_title("Training loss"); a1.set_xlabel("Epoch")
        a2.set_title("Balanced accuracy (%)"); a2.set_xlabel("Epoch"); a2.legend(loc="lower right")
        fig.suptitle(f"{NAMES[m]}, best setting, 5 seeds (dotted: kept epoch)", x=0.01, ha="left", fontsize=11)
        fig.savefig(P2 / "learning_curves_EP.png"); plt.close(fig)


if __name__ == "__main__":
    main()
