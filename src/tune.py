"""Tune the best classifiers of the default-parameter sweep.

Takes the best distinct algorithms from screen_all.py and searches their
hyperparameters, together with the number of selected features, using Optuna's
TPE sampler. The objective is balanced accuracy on the validation set. The test
set is never indexed.

Usage:
    python src/tune.py --device EP --trials 50
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import time
import warnings
from multiprocessing import Pool

import numpy as np
import optuna

from dataset import ROOT
from screen_all import bal_acc, catalogue

SEED = 0
STUDY_TIMEOUT = 3600          # seconds per algorithm
# "CV" variants tune themselves; they share a family with their base model.
FAMILY = {"LogisticRegressionCV": "LogisticRegression", "RidgeClassifierCV": "RidgeClassifier",
          "CalibratedClassifierCV": "LinearSVC"}


TUNABLE = {"LinearDiscriminantAnalysis", "LogisticRegression", "RidgeClassifier", "LinearSVC", "SGDClassifier",
           "Perceptron", "PassiveAggressiveClassifier", "QuadraticDiscriminantAnalysis", "GaussianNB", "BernoulliNB",
           "NearestCentroid", "KNeighborsClassifier", "SVC", "NuSVC", "MLPClassifier", "LGBMClassifier",
           "XGBClassifier", "HistGradientBoostingClassifier", "GradientBoostingClassifier",
           "RandomForestClassifier", "ExtraTreesClassifier", "AdaBoostClassifier", "BaggingClassifier",
           "DecisionTreeClassifier"}


def space(name, t):
    """Hyperparameter search space for one algorithm."""
    if name == "LinearDiscriminantAnalysis":
        return {"solver": "lsqr", "shrinkage": t.suggest_float("shrinkage", 1e-4, 1.0, log=True)}
    if name == "LogisticRegression":
        return {"C": t.suggest_float("C", 1e-4, 10, log=True), "max_iter": 1000}
    if name == "RidgeClassifier":
        return {"alpha": t.suggest_float("alpha", 1e-2, 1e5, log=True)}
    if name == "LinearSVC":
        return {"C": t.suggest_float("C", 1e-5, 1, log=True)}
    if name == "SGDClassifier":
        return {"loss": t.suggest_categorical("loss", ["hinge", "log_loss", "modified_huber"]),
                "alpha": t.suggest_float("alpha", 1e-6, 1e-1, log=True), "random_state": SEED}
    if name in ("Perceptron", "PassiveAggressiveClassifier"):
        return ({"alpha": t.suggest_float("alpha", 1e-6, 1e-1, log=True), "penalty": "l2", "random_state": SEED}
                if name == "Perceptron" else {"C": t.suggest_float("C", 1e-5, 1, log=True), "random_state": SEED})
    if name == "QuadraticDiscriminantAnalysis":
        return {"reg_param": t.suggest_float("reg_param", 1e-3, 1.0, log=True)}
    if name == "GaussianNB":
        return {"var_smoothing": t.suggest_float("var_smoothing", 1e-10, 1.0, log=True)}
    if name == "BernoulliNB":
        return {"alpha": t.suggest_float("alpha", 1e-3, 100, log=True), "binarize": t.suggest_float("binarize", -1, 1)}
    if name == "NearestCentroid":
        return {"shrink_threshold": t.suggest_float("shrink_threshold", 1e-3, 2.0, log=True)}
    if name == "KNeighborsClassifier":
        return {"n_neighbors": t.suggest_int("n_neighbors", 5, 500, log=True),
                "weights": t.suggest_categorical("weights", ["uniform", "distance"])}
    if name in ("SVC", "NuSVC"):
        p = {"gamma": t.suggest_float("gamma", 1e-5, 1e-1, log=True)}
        p |= {"C": t.suggest_float("C", 1e-2, 10, log=True)} if name == "SVC" else {"nu": t.suggest_float("nu", 0.2, 0.9)}
        return p
    if name == "MLPClassifier":
        return {"hidden_layer_sizes": (t.suggest_int("hidden", 16, 256, log=True),),
                "alpha": t.suggest_float("alpha", 1e-5, 10, log=True),
                "learning_rate_init": t.suggest_float("lr", 1e-4, 1e-2, log=True),
                "early_stopping": True, "max_iter": 100, "random_state": SEED}
    if name == "LGBMClassifier":
        return {"n_estimators": t.suggest_int("n_estimators", 50, 400), "learning_rate": t.suggest_float("lr", 0.005, 0.2, log=True),
                "num_leaves": t.suggest_int("num_leaves", 4, 64, log=True), "min_child_samples": t.suggest_int("min_child", 20, 500, log=True),
                "subsample": t.suggest_float("subsample", 0.5, 1.0), "subsample_freq": 1,
                "colsample_bytree": t.suggest_float("colsample", 0.3, 1.0), "reg_lambda": t.suggest_float("l2", 1e-3, 100, log=True),
                "random_state": SEED, "n_jobs": 1, "verbose": -1}
    if name == "XGBClassifier":
        return {"n_estimators": t.suggest_int("n_estimators", 50, 400), "learning_rate": t.suggest_float("lr", 0.005, 0.2, log=True),
                "max_depth": t.suggest_int("max_depth", 2, 8), "min_child_weight": t.suggest_float("min_child", 1, 200, log=True),
                "subsample": t.suggest_float("subsample", 0.5, 1.0), "colsample_bytree": t.suggest_float("colsample", 0.3, 1.0),
                "reg_lambda": t.suggest_float("l2", 1e-3, 100, log=True), "random_state": SEED, "n_jobs": 1}
    if name == "HistGradientBoostingClassifier":
        return {"max_iter": t.suggest_int("max_iter", 50, 300), "learning_rate": t.suggest_float("lr", 0.01, 0.3, log=True),
                "max_leaf_nodes": t.suggest_int("leaves", 4, 64, log=True), "min_samples_leaf": t.suggest_int("min_leaf", 20, 500, log=True),
                "l2_regularization": t.suggest_float("l2", 1e-3, 100, log=True), "random_state": SEED}
    if name == "GradientBoostingClassifier":
        return {"n_estimators": t.suggest_int("n_estimators", 30, 150), "learning_rate": t.suggest_float("lr", 0.01, 0.3, log=True),
                "max_depth": t.suggest_int("max_depth", 2, 5), "subsample": t.suggest_float("subsample", 0.5, 1.0),
                "max_features": "sqrt", "random_state": SEED}
    if name in ("RandomForestClassifier", "ExtraTreesClassifier"):
        return {"n_estimators": t.suggest_int("n_estimators", 100, 400), "max_depth": t.suggest_int("max_depth", 3, 20),
                "min_samples_leaf": t.suggest_int("min_leaf", 5, 300, log=True),
                "max_features": t.suggest_float("max_features", 0.05, 0.6), "random_state": SEED, "n_jobs": 1}
    if name == "AdaBoostClassifier":
        return {"n_estimators": t.suggest_int("n_estimators", 30, 300), "learning_rate": t.suggest_float("lr", 0.01, 2, log=True),
                "random_state": SEED}
    if name == "BaggingClassifier":
        return {"n_estimators": t.suggest_int("n_estimators", 10, 100), "max_samples": t.suggest_float("max_samples", 0.1, 1.0),
                "max_features": t.suggest_float("max_features", 0.2, 1.0), "random_state": SEED, "n_jobs": 1}
    if name == "DecisionTreeClassifier":
        return {"max_depth": t.suggest_int("max_depth", 2, 20), "min_samples_leaf": t.suggest_int("min_leaf", 5, 1000, log=True),
                "random_state": SEED}
    return None


def tune_one(job):
    dev, name, n_trials, ks = job
    warnings.filterwarnings("ignore")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cache = ROOT / "data" / "cache"
    Ftr = np.load(cache / f"{dev}_tune_train.npy", mmap_mode="r")
    Fva = np.load(cache / f"{dev}_tune_val.npy", mmap_mode="r")
    ytr, yva = np.load(cache / f"{dev}_screen_ytrain.npy"), np.load(cache / f"{dev}_screen_yval.npy")
    cls = catalogue()[0][name]
    t0 = time.time()

    def objective(t):
        k = t.suggest_categorical("k", ks)
        params = space(name, t)
        model = cls(**params).fit(np.asarray(Ftr[:, :k]), ytr)
        return bal_acc(yva, model.predict(np.asarray(Fva[:, :k])).astype(int))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials, timeout=STUDY_TIMEOUT, catch=(Exception,))
    done = [t for t in study.trials if t.value is not None]
    out = {"model": name, "trials_completed": len(done), "seconds": round(time.time() - t0),
           "best_val_bal_acc": study.best_value if done else None,
           "best_params": study.best_params if done else None,
           "all_trials": [{"value": t.value, "params": t.params} for t in done]}
    print(f"  tuned {name}: best {out['best_val_bal_acc']} in {len(done)} trials ({out['seconds']}s)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="EP")
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--models", nargs="+", default=None,
                    help="tune these algorithms instead of reading the top ones from the sweep")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    dev = args.device

    runs = [json.loads(f.read_text()) for f in sorted((ROOT / "results" / f"screen_all_{dev}").glob("*.json"))]
    ok = sorted((r for r in runs if r.get("status") == "ok" and not r["subsample"]),
                key=lambda r: -r["val_bal_acc"])
    chosen, default_score = [], {}
    for r in ok:
        fam = FAMILY.get(r["model"], r["model"])
        if fam in default_score:
            continue
        if fam not in TUNABLE or fam not in catalogue()[0]:
            continue                      # nothing to tune (for example a baseline or a parameter-free model)
        default_score[fam] = r["val_bal_acc"]          # best default-parameter score of the family
        if args.models is None and len(chosen) < args.top:
            chosen.append(fam)
    if args.models is not None:
        chosen = args.models

    # Scaled matrices of the ranked features (training-set statistics).
    from screen import fit_scaler
    from split import make_split
    d = np.load(ROOT / "data" / "features" / f"{dev}_pool.npz")
    ranked = np.load(ROOT / "data" / "features" / f"{dev}_pool_ranked.npy")
    ks = [k for k in (25, 50, 100, 200, 500, 1000) if k < len(ranked)] + [int(len(ranked))]
    sets, _ = make_split(d["y"], d["order"])
    F = d["F"][:, ranked]
    scale = fit_scaler(F[sets["train"]])
    cache = ROOT / "data" / "cache"
    np.save(cache / f"{dev}_tune_train.npy", scale(F[sets["train"]]))
    np.save(cache / f"{dev}_tune_val.npy", scale(F[sets["val"]]))
    del F, d

    print("tuning:", chosen, "feature counts:", ks, flush=True)
    with Pool(min(args.workers, len(chosen))) as pool:
        studies = pool.map(tune_one, [(dev, name, args.trials, ks) for name in chosen])
    for s in studies:
        s["default_val_bal_acc"] = default_score.get(s["model"])
    # Keep studies of earlier invocations for other algorithms.
    out_path = ROOT / "results" / f"tune_{dev}.json"
    previous = json.loads(out_path.read_text())["studies"] if out_path.exists() else []
    studies = [s for s in previous if s["model"] not in chosen] + studies
    out = {"device": dev, "trials_requested": args.trials, "study_timeout_seconds": STUDY_TIMEOUT,
           "feature_counts": ks, "studies": studies, "note": "Validation set only. The test set was not used."}
    out_path.write_text(json.dumps(out, indent=1))
    for s in sorted(studies, key=lambda s: -(s["best_val_bal_acc"] or 0)):
        print(f"{s['model']:32s} default {s['default_val_bal_acc']} -> tuned {s['best_val_bal_acc']} {s['best_params']}")


if __name__ == "__main__":
    main()
