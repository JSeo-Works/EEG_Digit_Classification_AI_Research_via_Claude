"""Every available classifier with default parameters.

Runs each scikit-learn classifier that can be built with defaults, plus
LightGBM and XGBoost, on the top-K selected features, scored on validation.

Rules fixed before running:
  - one fit may take at most TIME_LIMIT seconds;
  - a fit that exceeds it is retried on a random 10,000-trial subsample of
    the training set, and dropped (and listed) if that also exceeds the limit;
  - classifiers known not to scale to 45,000 trials start on the subsample.

Feature ranking and scaling come from the training set (see analyze_pool.py).
The test set is never indexed. Results are written one file per run, so an
interrupted sweep resumes where it stopped.

Usage:
    python src/screen_all.py --device EP --ks 50 200 500
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import inspect
import json
import time
import warnings
from multiprocessing import Process

import numpy as np

from dataset import ROOT
from screen import fit_scaler
from split import make_split

TIME_LIMIT = 1800
SUBSAMPLE = 10_000
SEED = 0
EXCLUDED = {
    "CategoricalNB": "needs categorical inputs",
    "SelfTrainingClassifier": "semi-supervised wrapper that needs a base estimator",
}
NEEDS_BASE_ESTIMATOR = "wrapper that needs a base estimator"
SUBSAMPLE_FIRST = {"GaussianProcessClassifier", "LabelPropagation", "LabelSpreading"}
NON_NEGATIVE = {"MultinomialNB", "ComplementNB"}


def catalogue():
    """name -> constructor for every classifier that can be built with defaults."""
    from lightgbm import LGBMClassifier
    from sklearn.utils import all_estimators
    from xgboost import XGBClassifier

    out, skipped = {}, dict(EXCLUDED)
    for name, cls in all_estimators(type_filter="classifier"):
        if name in EXCLUDED:
            continue
        try:
            cls()
        except TypeError:
            skipped[name] = NEEDS_BASE_ESTIMATOR
            continue
        out[name] = cls
    out["LGBMClassifier"] = LGBMClassifier
    out["XGBClassifier"] = XGBClassifier
    return out, skipped


def build(name, cls):
    params = inspect.signature(cls.__init__).parameters
    kw = {}
    if "random_state" in params:
        kw["random_state"] = SEED
    if "n_jobs" in params:
        kw["n_jobs"] = 1
    if name == "LogisticRegression":
        kw["max_iter"] = 1000            # the default of 100 does not converge here
    if name == "LGBMClassifier":
        kw["verbose"] = -1
    if name == "RadiusNeighborsClassifier":
        kw["outlier_label"] = "most_frequent"   # otherwise it fails on points without neighbours
    return cls(**kw)


def bal_acc(y, pred, n_classes=10):
    hit = np.bincount(y[pred == y], minlength=n_classes)
    return float((hit / np.bincount(y, minlength=n_classes)).mean())


def run_job(dev, name, k, subsample, out_path):
    warnings.filterwarnings("ignore")
    cache = ROOT / "data" / "cache"
    Ftr = np.load(cache / f"{dev}_screen_train.npy", mmap_mode="r")[:, :k]
    Fva = np.load(cache / f"{dev}_screen_val.npy", mmap_mode="r")[:, :k]
    ytr, yva = np.load(cache / f"{dev}_screen_ytrain.npy"), np.load(cache / f"{dev}_screen_yval.npy")
    Ftr, Fva = np.asarray(Ftr), np.asarray(Fva)
    if subsample:
        idx = np.sort(np.random.default_rng(SEED).choice(len(ytr), SUBSAMPLE, replace=False))
        Ftr, ytr = Ftr[idx], ytr[idx]
    if name in NON_NEGATIVE:
        lo, hi = Ftr.min(0), Ftr.max(0)
        rng_ = np.where(hi > lo, hi - lo, 1.0)
        Ftr, Fva = (Ftr - lo) / rng_, np.clip((Fva - lo) / rng_, 0, 1)
    cls = catalogue()[0][name]
    t0 = time.time()
    try:
        model = build(name, cls).fit(Ftr, ytr)
        res = {"status": "ok", "val_bal_acc": bal_acc(yva, model.predict(Fva).astype(int)),
               # training score on the first 5,000 training trials only (prediction is slow for some models)
               "train_bal_acc": bal_acc(ytr[:5000], model.predict(Ftr[:5000]).astype(int))}
    except Exception as e:
        res = {"status": "error", "error": repr(e)[:300]}
    res |= {"model": name, "k": k, "n_train": int(len(ytr)), "subsample": bool(subsample),
            "seconds": round(time.time() - t0, 1)}
    out_path.write_text(json.dumps(res))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="EP")
    ap.add_argument("--ks", type=int, nargs="+", default=[50, 200])
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    dev = args.device

    # Scaled matrices of the top max(K) ranked features, shared with the workers.
    cache = ROOT / "data" / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    d = np.load(ROOT / "data" / "features" / f"{dev}_pool.npz")
    ranked = np.load(ROOT / "data" / "features" / f"{dev}_pool_ranked.npy")
    ks = sorted({min(k, len(ranked)) for k in args.ks})
    cols = ranked[: max(ks)]
    sets, _ = make_split(d["y"], d["order"])
    tr, va = sets["train"], sets["val"]                      # test is not touched
    F = d["F"][:, cols]
    scale = fit_scaler(F[tr])
    np.save(cache / f"{dev}_screen_train.npy", scale(F[tr]))
    np.save(cache / f"{dev}_screen_val.npy", scale(F[va]))
    np.save(cache / f"{dev}_screen_ytrain.npy", d["y"][tr])
    np.save(cache / f"{dev}_screen_yval.npy", d["y"][va])
    del F, d

    models, skipped = catalogue()
    out_dir = ROOT / "results" / f"screen_all_{dev}"
    out_dir.mkdir(parents=True, exist_ok=True)
    queue = [(name, k, name in SUBSAMPLE_FIRST) for k in ks for name in models]
    running, t_start = [], time.time()

    def path(name, k, sub):
        return out_dir / f"{name}__k{k}{'__sub' if sub else ''}.json"

    def done(name, k):
        return any(path(name, k, s).exists() for s in (False, True))

    queue = [j for j in queue if not done(j[0], j[1])]
    print(f"{len(models)} classifiers x {len(ks)} feature sets, {len(queue)} runs to do", flush=True)

    # A fit with more features is slower. Once a classifier exceeds the limit at
    # some K, larger K start on the subsample (or are dropped, if the subsample
    # run was the one that exceeded it) instead of spending the limit again.
    full_over, sub_over = {}, {}
    for f in out_dir.glob("*__sub.json"):
        r = json.loads(f.read_text())
        if r.get("status") in ("time_limit", "crashed"):
            sub_over[r["model"]] = min(r["k"], sub_over.get(r["model"], 10 ** 9))
        elif r["model"] not in SUBSAMPLE_FIRST:
            full_over[r["model"]] = min(r["k"], full_over.get(r["model"], 10 ** 9))

    def next_job():
        while queue:
            name, k, sub = queue.pop(0)
            if k >= sub_over.get(name, 10 ** 9):
                path(name, k, True).write_text(json.dumps(
                    {"status": "not_run", "model": name, "k": k, "subsample": True, "seconds": None,
                     "note": "not run: a smaller feature set already exceeded the time or memory limit on the subsample"}))
                print(f"  {name} k={k}: skipped, a smaller feature set already exceeded a limit", flush=True)
                continue
            if not sub and k >= full_over.get(name, 10 ** 9):
                sub = True
            return name, k, sub
        return None
    while queue or running:
        for job in list(running):
            proc, (name, k, sub), t0 = job
            if not proc.is_alive():
                running.remove(job)
                p = path(name, k, sub)
                msg = json.loads(p.read_text()) if p.exists() else {"status": "crashed"}
                if not p.exists():
                    # The process died without a result: in practice, killed for lack of memory.
                    p.write_text(json.dumps({"status": "crashed", "model": name, "k": k, "subsample": sub,
                                             "note": "process killed, most likely out of memory"}))
                    if sub:
                        sub_over[name] = min(k, sub_over.get(name, 10 ** 9))
                    else:
                        queue.insert(0, (name, k, True))
                print(f"  [{time.time() - t_start:6.0f}s] {name:32s} k={k:<5d} {'sub ' if sub else '    '}"
                      f"{msg.get('status')} val={msg.get('val_bal_acc')} ({msg.get('seconds')}s)", flush=True)
            elif time.time() - t0 > TIME_LIMIT:
                proc.terminate(); proc.join()
                running.remove(job)
                if not sub:
                    full_over[name] = min(k, full_over.get(name, 10 ** 9))
                    queue.insert(0, (name, k, True))
                    print(f"  {name} k={k}: over the time limit, retrying on a {SUBSAMPLE}-trial subsample", flush=True)
                else:
                    sub_over[name] = min(k, sub_over.get(name, 10 ** 9))
                    path(name, k, True).write_text(json.dumps(
                        {"status": "time_limit", "model": name, "k": k, "subsample": True, "seconds": TIME_LIMIT}))
                    print(f"  {name} k={k}: over the time limit on the subsample too, excluded", flush=True)
        while len(running) < args.workers:
            job = next_job()
            if job is None:
                break
            proc = Process(target=run_job, args=(dev, job[0], job[1], job[2], path(*job)))
            proc.start()
            running.append((proc, job, time.time()))
        time.sleep(2)

    runs = [json.loads(p.read_text()) for p in sorted(out_dir.glob("*.json"))]
    summary = {"device": dev, "ks": ks, "time_limit_seconds": TIME_LIMIT, "subsample_size": SUBSAMPLE,
               "not_run": skipped, "runs": runs,
               "note": "Validation set only. The test set was not used."}
    (ROOT / "results" / f"screen_all_{dev}.json").write_text(json.dumps(summary, indent=1))
    ok = sorted((r for r in runs if r.get("status") == "ok"), key=lambda r: -r["val_bal_acc"])
    for r in ok[:12]:
        print(f"  {r['model']:32s} k={r['k']:<5d} val {r['val_bal_acc']:.4f} train {r['train_bal_acc']:.3f}"
              f"{' (subsample)' if r['subsample'] else ''}")


if __name__ == "__main__":
    main()
