"""Final evaluation: open the test set once for the three frozen candidates.

The candidates, the preprocessing and the statistics were fixed in writing and
committed before this script was written. Nothing here is fitted or tuned on test trials.

  1  Phase 1 best: shrinkage LDA on the top 500 pool features, fitted on the
     training set (the same model that scored 18.83% on validation)
  2  Phase 2 best: TAPNet (search trial 19), mean class probability of the saved seed 1-5 weights
  3  the equal-weight average of the probabilities of 1 and 2

Reported but not used for the verdict: TAPNet with the eye-movement proxies
regressed out (ocular) and the same 10 channels without regression (ten_raw),
and each TAPNet seed on its own.

Safety check: every TAPNet seed (full, ocular, ten_raw) must reproduce its recorded
validation score exactly, and the LDA its 18.83%; otherwise the script stops
before scoring the test set.

Usage:
    python src/test_eval.py
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import json

import numpy as np
from scipy.stats import binom

import dl_data
from dataset import ROOT, detrend_trials, load_events
from dl_analyze import load_models
from dl_train import bal_acc, predict_proba
from split import make_split

OUT = ROOT / "results" / "test"
BEST = ("tapnet", 19)
BLOCK = 100
N_BOOT = 2000
BOOT_SEED = 0
N_CANDIDATES = 3
EXPECTED_VAL = {"lda": 0.18831258064479572}
VAL_FLOAT16_SUMMARY = {"tapnet": 0.22477363547028317, "combined": 0.21260556175271103}   # from float16-saved probabilities
SHRINKAGE = 0.016079470964203296


def test_trials():
    """Test trials, preprocessed exactly like the Phase 2 cache (training-set scale, clip)."""
    data = load_events(dl_data.DEVICE, digits_only=True)
    sets, _ = make_split(data["y"], data["order"])
    te, va = sets["test"], sets["val"]
    assert data["order"][te].min() >= data["order"][va].max() + 100
    base = dl_data.load()
    X = np.clip(detrend_trials(data["X"][te]) / base["scale"][None, :, None], -base["clip"], base["clip"])
    return X.astype(np.float32), data["y"][te], data["order"][te], base


def lda_proba():
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from screen import fit_scaler
    d = np.load(ROOT / "data" / "features" / "EP_pool.npz")
    ranked = np.load(ROOT / "data" / "features" / "EP_pool_ranked.npy")
    sets, _ = make_split(d["y"], d["order"])
    F = d["F"][:, ranked[:500]]
    scale = fit_scaler(F[sets["train"]])
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=SHRINKAGE)
    lda.fit(scale(F[sets["train"]]), d["y"][sets["train"]])
    return {p: (lda.predict_proba(scale(F[sets[p]])), d["y"][sets[p]], d["order"][sets[p]]) for p in ("val", "test")}


def seed_probas(nets, X):
    return [predict_proba(n, X) for n in nets]


def ocular_apply(base, X):
    """Apply the eye-movement regression fitted on the fit trials (no refit)."""
    _, keep, coefs = dl_data.remove_ocular({"X_fit": base["X_fit"], "X_stop": base["X_stop"][:1],
                                            "X_val": base["X_val"][:1]})
    CH = dl_data.CH
    h = X[:, CH.index("F7")] - X[:, CH.index("F8")]
    v = 0.5 * (X[:, CH.index("AF3")] + X[:, CH.index("AF4")])
    P = np.stack([h, v], axis=-1)
    return np.stack([X[:, CH.index(c)] - P @ np.array(coefs[c], dtype=np.float32) for c in keep], axis=1).astype(np.float32)


def blocks(order):
    """Contiguous blocks of BLOCK test trials in recording order (indices into the test arrays)."""
    idx = np.argsort(order, kind="stable")
    return [idx[i:i + BLOCK] for i in range(0, len(idx), BLOCK)]


def bootstrap(y, preds, order):
    """Block-bootstrap balanced accuracy for each prediction vector; same resamples for all."""
    bl = blocks(order)
    rng = np.random.default_rng(BOOT_SEED)
    out = {k: [] for k in preds}
    for _ in range(N_BOOT):
        pick = np.concatenate([bl[i] for i in rng.integers(0, len(bl), len(bl))])
        for k, p in preds.items():
            out[k].append(bal_acc(y[pick], p[pick], 10))
    return {k: np.array(v) for k, v in out.items()}


def ci(a):
    lo, hi = np.percentile(a, [2.5, 97.5])
    return [float(lo), float(hi)]


def score(y, proba):
    pred = proba.argmax(1)
    k, n = int((pred == y).sum()), len(y)
    p = float(binom.sf(k - 1, n, 0.1))
    cm = np.zeros((10, 10), int)
    np.add.at(cm, (y, pred), 1)
    return pred, {"bal_acc": bal_acc(y, pred, 10), "acc": k / n, "n_correct": k, "n": n,
                  "binom_p_one_sided": p, "binom_p_bonferroni": min(1.0, p * N_CANDIDATES),
                  "recall_by_digit": (np.diag(cm) / cm.sum(1)).tolist(),
                  "precision_by_digit": (np.diag(cm) / np.maximum(cm.sum(0), 1)).tolist(),
                  "predicted_share": (cm.sum(0) / n).tolist(), "confusion": cm.tolist()}


def band(b):
    return ("below 10.7%: no signal" if b < 0.107 else "10.7-17%: weak but real" if b < 0.17
            else "17-30%" if b <= 0.30 else "above 30%: audit for leakage first")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    X_te, y_te, order_te, base = test_trials()
    yv = base["y_val"]

    # Models (frozen weights).
    m, t = BEST
    nets = {v: load_models(m, t, v) for v in ("full", "ocular", "ten_raw")}
    assert all(len(n) == 5 for n in nets.values()), {k: len(v) for k, v in nets.items()}
    lda = lda_proba()
    assert np.array_equal(lda["val"][1], yv) and np.array_equal(lda["val"][2], base["order_val"])
    assert np.array_equal(lda["test"][1], y_te) and np.array_equal(lda["test"][2], order_te)

    # Safety check on validation before any test score. Every seed must reproduce its
    # recorded validation score exactly (the saved validation probabilities are float16,
    # so ensemble scores are compared per seed, not against the float16-based summary).
    ten = [c for c in dl_data.CH if c not in ("F7", "F8", "AF3", "AF4")]
    Xv = {"full": base["X_val"], "ocular": ocular_apply(base, base["X_val"]),
          "ten_raw": np.ascontiguousarray(dl_data.select(base["X_val"], channels=ten))}
    prefix = {"full": "seed_tapnet_t019", "ocular": "ctl_ocular_tapnet_t019", "ten_raw": "ctl_ten_raw_tapnet_t019"}
    pv_seeds = {}
    for v in ("full", "ocular", "ten_raw"):
        pv_seeds[v] = seed_probas(nets[v], Xv[v])
        for s, p in enumerate(pv_seeds[v], 1):
            want = json.loads((ROOT / "results" / "phase2" / "runs" / f"{prefix[v]}_s{s}.json").read_text())["val_bal_acc"]
            got = bal_acc(yv, p.argmax(1), 10)
            if got != want:        # exact on the machine that trained the models; another CPU or BLAS may differ in the last digits
                raise SystemExit(f"validation check failed for {prefix[v]}_s{s}: {got} != {want}; test set not scored")
    pv = np.mean(pv_seeds["full"], 0)
    val = {"lda": bal_acc(yv, lda["val"][0].argmax(1), 10), "tapnet": bal_acc(yv, pv.argmax(1), 10),
           "combined": bal_acc(yv, (lda["val"][0] + pv).argmax(1), 10)}
    if val["lda"] != EXPECTED_VAL["lda"]:
        raise SystemExit(f"validation check failed for lda: {val['lda']}; test set not scored")
    print("validation check passed (15 seeds exact, LDA exact). Full-precision validation:",
          {k: round(100 * v, 3) for k, v in val.items()})

    # Test probabilities.
    p_lda = lda["test"][0]
    seeds_full = seed_probas(nets["full"], X_te)
    p_tap = np.mean(seeds_full, 0)
    X_oc = ocular_apply(base, X_te)
    X_ten = np.ascontiguousarray(dl_data.select(X_te, channels=[c for c in dl_data.CH if c not in ("F7", "F8", "AF3", "AF4")]))
    seeds_oc = seed_probas(nets["ocular"], X_oc)
    seeds_ten = seed_probas(nets["ten_raw"], X_ten)
    probs = {"lda": p_lda, "tapnet": p_tap, "combined": (p_lda + p_tap) / 2}
    np.savez_compressed(OUT / "test_proba_EP.npz", y=y_te, order=order_te, lda=p_lda,
                        tapnet_seeds=np.stack(seeds_full), ocular_seeds=np.stack(seeds_oc),
                        ten_raw_seeds=np.stack(seeds_ten))

    res = {"note": "Test set opened once on 2026-12-01 under a protocol fixed in writing beforehand. "
                   "Balanced accuracy is the main metric; chance 10%.",
           "n_test": int(len(y_te)), "per_digit_n": np.bincount(y_te, minlength=10).tolist(),
           "validation_full_precision": val, "validation_float16_summary": VAL_FLOAT16_SUMMARY, "candidates": {}, "extra": {}}
    preds = {}
    for k, p in probs.items():
        preds[k], res["candidates"][k] = score(y_te, p)
        res["candidates"][k]["band"] = band(res["candidates"][k]["bal_acc"])
    res["significance_threshold_acc"] = float((binom.isf(0.05 / N_CANDIDATES, len(y_te), 0.1) + 1) / len(y_te))

    seed_scores = {v: [bal_acc(y_te, s.argmax(1), 10) for s in ss]
                   for v, ss in (("tapnet", seeds_full), ("ocular", seeds_oc), ("ten_raw", seeds_ten))}
    for v in ("ocular", "ten_raw"):
        ss = seeds_oc if v == "ocular" else seeds_ten
        pe = np.mean(ss, 0).argmax(1)
        preds[v] = pe
        res["extra"][v] = {"seed_scores": seed_scores[v], "seed_mean": float(np.mean(seed_scores[v])),
                           "seed_ensemble_bal_acc": bal_acc(y_te, pe, 10)}
    res["extra"]["tapnet_single_seeds"] = {"seed_scores": seed_scores["tapnet"],
                                           "seed_mean": float(np.mean(seed_scores["tapnet"]))}
    res["extra"]["agreement_lda_tapnet"] = float((preds["lda"] == preds["tapnet"]).mean())

    boot = bootstrap(y_te, preds, order_te)
    res["bootstrap"] = {"block_trials": BLOCK, "n_resamples": N_BOOT, "seed": BOOT_SEED,
                        "ci95": {k: ci(v) for k, v in boot.items()},
                        "diff_ci95": {"tapnet_minus_lda": ci(boot["tapnet"] - boot["lda"]),
                                      "combined_minus_tapnet": ci(boot["combined"] - boot["tapnet"]),
                                      "combined_minus_lda": ci(boot["combined"] - boot["lda"]),
                                      "tapnet_minus_ocular": ci(boot["tapnet"] - boot["ocular"]),
                                      "ten_raw_minus_ocular": ci(boot["ten_raw"] - boot["ocular"])},
                        "share_tapnet_above_lda": float((boot["tapnet"] > boot["lda"]).mean())}
    res["val_to_test_drop_pt"] = {k: round(100 * (val[k] - res["candidates"][k]["bal_acc"]), 2) for k in val}

    (OUT / "test_EP.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: {kk: (round(100 * vv, 2) if isinstance(vv, float) and kk in ("bal_acc", "acc") else vv)
                          for kk, vv in v.items() if kk in ("bal_acc", "acc", "n_correct", "binom_p_bonferroni", "band")}
                      for k, v in res["candidates"].items()}, indent=1))
    print(json.dumps({"extra": res["extra"], "bootstrap": res["bootstrap"], "drop": res["val_to_test_drop_pt"]}, indent=1))
    figures(res)


def figures(res):
    import plotstyle
    plt = plotstyle.apply()
    S = plotstyle.SERIES
    c = res["candidates"]
    names = [("lda", "1  Phase 1 LDA"), ("tapnet", "2  TAPNet, 5-seed ensemble"), ("combined", "3  LDA + TAPNet")]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    y = np.arange(len(names))[::-1]
    for yi, (k, lab) in zip(y, names):
        lo, hi = res["bootstrap"]["ci95"][k]
        b = c[k]["bal_acc"]
        ax.barh(yi, 100 * b, height=0.55, color=S[0])
        ax.errorbar(100 * b, yi, xerr=[[100 * (b - lo)], [100 * (hi - b)]], color=plotstyle.TEXT, lw=1, capsize=3)
        ax.text(100 * hi + 0.4, yi, f"{100 * b:.1f}%", va="center", fontsize=9, color=plotstyle.TEXT)
    ax.axvline(10, color=plotstyle.TEXT_SECONDARY, lw=1, ls=":")
    ax.set_yticks(y, [lab for _, lab in names]); ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 100 * max(res["bootstrap"]["ci95"][k][1] for k, _ in names) + 5)
    ax.set_xlabel("Test balanced accuracy (%), block-bootstrap 95% CI; chance 10%")
    ax.set_title("Final candidates on the test set (scored once)")
    fig.savefig(OUT / "test_candidates_EP.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.4))
    x = np.arange(10); w = 0.38
    r1 = 100 * np.array(c["lda"]["recall_by_digit"]); r2 = 100 * np.array(c["tapnet"]["recall_by_digit"])
    ax.bar(x - w / 2 - 0.01, r1, w, color=plotstyle.NEUTRAL, label="Phase 1 LDA")
    ax.bar(x + w / 2 + 0.01, r2, w, color=S[0], label="TAPNet, 5-seed ensemble")
    ax.axhline(10, color=plotstyle.TEXT_SECONDARY, lw=1, ls=":")
    ax.set_xticks(x, [str(i) for i in x]); ax.set_xlabel("Digit"); ax.set_ylabel("Test recall (%)")
    ax.set_ylim(0, max(r1.max(), r2.max()) + 10)
    ax.legend(frameon=False, loc="upper center", ncol=2); ax.grid(axis="x", visible=False)
    ax.set_title("Recall by digit on the test set")
    fig.savefig(OUT / "test_recall_by_digit_EP.png"); plt.close(fig)


if __name__ == "__main__":
    main()
