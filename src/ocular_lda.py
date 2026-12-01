"""Phase 1 LDA with the eye-movement proxies removed (validation set only).

Same pipeline as the Phase 1 best model (feature pool -> training-set selection
-> top 500 -> scaler -> shrinkage LDA 0.016), recomputed on three signals:

  full14    the original 14 channels (check: should reproduce 18.83%)
  ten_raw   the 10 channels without F7, F8, AF3, AF4, no regression
  ocular    the same 10 channels after regressing out F7 - F8 and mean(AF3, AF4)

The regression is the one used for TAPNet in Phase 2 (one least-squares
coefficient pair per channel, label-free), fitted on the training trials of
the detrended raw signal. Only training and validation trials are used; test
trials are dropped right after loading. The protocol was written down before
the run.

Usage:
    python src/ocular_lda.py
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import time
from multiprocessing import get_context

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

import pool as P
from analyze_pool import EXCLUDED_FROM_POOL, bal_acc, select
from dataset import CHANNELS, ROOT, SFREQ, detrend_trials, load_events
from screen import fit_scaler
from split import make_split

CH = CHANNELS["EP"]
PROXIES = ("F7", "F8", "AF3", "AF4")
TEN = [c for c in CH if c not in PROXIES]
K = 500
SHRINKAGE = 0.016079470964203296
BLOCK, N_BOOT, BOOT_SEED = 100, 2000, 0
OUT = ROOT / "results" / "extra"


def register(dev, chans):
    """Make pool.py treat a channel subset as its own device."""
    CHANNELS[dev], SFREQ[dev] = chans, SFREQ["EP"]
    P.PAIRS[dev] = [(a, b) for a, b in P.PAIRS["EP"] if a in chans and b in chans]
    P.REGIONS[dev] = {r: [c for c in cs if c in chans] for r, cs in P.REGIONS["EP"].items()}
    P.REGIONS[dev] = {r: cs for r, cs in P.REGIONS[dev].items() if cs}


def regress_out(X_raw, train):
    """The 10 non-proxy channels with the eye proxies regressed out.

    Coefficients are fitted on the detrended training trials (as for TAPNet) and
    applied to the raw trials; pool.extract then detrends once. Detrending is
    linear, so this equals regressing the detrended signal, without detrending
    twice (detrending twice changes the features at float precision).
    """
    def proxies(Z):
        h = Z[:, CH.index("F7")] - Z[:, CH.index("F8")]
        v = 0.5 * (Z[:, CH.index("AF3")] + Z[:, CH.index("AF4")])
        return np.stack([h, v], axis=-1)                    # (trials, samples, 2)
    Xd = detrend_trials(X_raw[train])
    Pt = proxies(Xd).reshape(-1, 2).astype(np.float64)
    out, coefs = [], {}
    Pall = proxies(X_raw)
    for c in TEN:
        b = np.linalg.lstsq(Pt, Xd[:, CH.index(c)].reshape(-1).astype(np.float64), rcond=None)[0]
        coefs[c] = b.tolist()
        out.append(X_raw[:, CH.index(c)] - (Pall @ b).astype(X_raw.dtype))
    return np.stack(out, axis=1), coefs


def pool_features(X, y, train, dev, workers=4, chunk=1500):
    n = len(y)
    _, names, groups, _ = P.extract(X[:8], dev)
    P._G["X"], P._G["dev"] = X, dev
    spans = [(a, min(a + chunk, n)) for a in range(0, n, chunk)]
    F = np.zeros((n, len(names)), np.float32)
    covs = None
    with get_context("fork").Pool(workers) as pool:
        for a, Fa, ca in pool.imap_unordered(P._work, spans):
            F[a:a + len(Fa)] = Fa
            if covs is None:
                covs = {k: np.zeros((n,) + v.shape[1:], np.float32) for k, v in ca.items()}
            for k, v in ca.items():
                covs[k][a:a + len(v)] = v
    f_feats, f_names, f_groups, notes = P.fitted_groups(X, y, covs, train, dev)
    F = np.concatenate([F] + f_feats, axis=1)
    names, groups = np.array(names + f_names), np.array(groups + f_groups)
    F[~np.isfinite(F)] = 0.0
    return F, names, groups, notes


def blocks(order):
    idx = np.argsort(order, kind="stable")
    return [idx[i:i + BLOCK] for i in range(0, len(idx), BLOCK)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data = load_events("EP", digits_only=True)
    sets, _ = make_split(data["y"], data["order"])
    keep = np.sort(np.concatenate([sets["train"], sets["val"]]))      # test trials are dropped here
    X = data["X"][keep]                                              # raw: pool.extract detrends once
    y, order = data["y"][keep], data["order"][keep]
    tr = np.flatnonzero(np.isin(keep, sets["train"]))
    va = np.flatnonzero(np.isin(keep, sets["val"]))
    del data

    X_oc, coefs = regress_out(X, tr)
    register("EP10", TEN)
    signals = {"full14": ("EP", X), "ten_raw": ("EP10", np.ascontiguousarray(X[:, [CH.index(c) for c in TEN]])),
               "ocular": ("EP10", X_oc)}

    res = {"note": "Validation set only; test trials were not used.", "k": K, "shrinkage": SHRINKAGE,
           "regression_coefficients": coefs, "conditions": {}}
    preds = {}
    for cond, (dev, Xc) in signals.items():
        F, names, groups, notes = pool_features(Xc, y, tr, dev)
        scale_sel = fit_scaler(F[tr])
        Ftr_s = scale_sel(F[tr])
        pool_cols = np.flatnonzero(~np.isin(groups, EXCLUDED_FROM_POOL))
        ranked, kept, _ = select(Ftr_s, y[tr], pool_cols)
        del Ftr_s
        cols = ranked[:K]
        Fk = F[:, cols]
        scale = fit_scaler(Fk[tr])
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=SHRINKAGE).fit(scale(Fk[tr]), y[tr])
        pv = lda.predict_proba(scale(Fk[va]))
        preds[cond] = pv.argmax(1)
        g = groups[cols]
        res["conditions"][cond] = {
            "n_channels": int(Xc.shape[1]), "n_features": int(F.shape[1]), "n_passing_fdr": int(len(ranked)),
            "n_used": int(len(cols)), "val_bal_acc": bal_acc(y[va], preds[cond]),
            "features_by_group": {k: int((g == k).sum()) for k in dict.fromkeys(g)},
            "notes": notes, "seconds_so_far": round(time.time() - t0)}
        np.save(OUT / f"ocular_lda_val_proba_{cond}.npy", pv.astype(np.float32))
        print(cond, json.dumps({k: v for k, v in res["conditions"][cond].items() if k != "features_by_group"}), flush=True)
        del F, Fk

    # Block bootstrap on the validation set (same scheme as the test evaluation).
    yv, bl = y[va], blocks(order[va])
    rng = np.random.default_rng(BOOT_SEED)
    boot = {k: [] for k in preds}
    for _ in range(N_BOOT):
        pick = np.concatenate([bl[i] for i in rng.integers(0, len(bl), len(bl))])
        for k, p in preds.items():
            boot[k].append(bal_acc(yv[pick], p[pick]))
    boot = {k: np.array(v) for k, v in boot.items()}
    ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    res["bootstrap_ci95"] = {k: ci(v) for k, v in boot.items()}
    res["diff_ci95"] = {"full14_minus_ten_raw": ci(boot["full14"] - boot["ten_raw"]),
                        "ten_raw_minus_ocular": ci(boot["ten_raw"] - boot["ocular"]),
                        "full14_minus_ocular": ci(boot["full14"] - boot["ocular"])}
    acc = {k: v["val_bal_acc"] for k, v in res["conditions"].items()}
    res["retained_above_chance"] = {"lda": (acc["ocular"] - 0.1) / (acc["full14"] - 0.1)}
    tap = json.loads((ROOT / "results" / "phase2" / "summary_EP.json").read_text())
    t_full = tap["best_per_model"]["tapnet"]["mean"]
    t_oc = tap["controls"]["ocular"]["mean"]
    res["retained_above_chance"]["tapnet_seed_mean"] = (t_oc - 0.1) / (t_full - 0.1)
    gap = res["retained_above_chance"]["tapnet_seed_mean"] - res["retained_above_chance"]["lda"]
    res["verdict"] = ("LDA relies more on the eye channels" if gap >= 0.10 else
                      "TAPNet relies more on the eye channels" if gap <= -0.10 else "similar")
    res["seconds"] = round(time.time() - t0)
    (OUT / "ocular_lda_EP.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("bootstrap_ci95", "diff_ci95", "retained_above_chance", "verdict")}, indent=1))


if __name__ == "__main__":
    main()
