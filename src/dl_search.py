"""Phase 2: hyperparameter search for one model with Optuna.

Rules fixed before running:
  - TPE sampler, 30 distinct settings per model, objective = validation
    balanced accuracy of the weights chosen by early stopping on the stop set;
  - at epoch 10 a trial is stopped if its validation score is below the median
    of the finished trials at that epoch (the first 5 trials are never stopped).

Runs in chunks that end before the 2-hour limit the project's environment puts
on a background job. The study
lives in a journal file; a trial cut off by the deadline keeps its checkpoint
and is resumed by the next chunk. Results: results/phase2/search/<model>/.

Usage:
    python src/dl_search.py --model eegnet --trials 30 --workers 4 --minutes 105
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import fcntl
import json
import multiprocessing as mp
import time
import warnings

import optuna
import torch
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import TrialState

from dataset import ROOT
import dl_data
from dl_train import Interrupted, train

OUT = ROOT / "results" / "phase2" / "search"
CKPT = ROOT / "data" / "cache" / "phase2_ckpt"
SEED = 0
PRUNE_EPOCH = 10


def space(model, t):
    """Search space. Returns (params, lr, wd, aug)."""
    lr = t.suggest_float("lr", 1e-4, 1e-2, log=True)
    wd = t.suggest_float("wd", 1e-4, 1e-1, log=True)
    dropout = t.suggest_float("dropout", 0.1, 0.6)
    aug = {k: t.suggest_categorical(f"aug_{k}", [False, True]) for k in ("shift", "noise", "chdrop", "scale")}
    if model in ("eegnet", "tcnet"):
        F1 = t.suggest_categorical("F1", [4, 8, 16])
        D = t.suggest_categorical("D", [1, 2, 4])
        params = {"F1": F1, "D": D, "F2": F1 * D, "k1": t.suggest_categorical("k1", [16, 32, 64]),
                  "dropout": dropout}
        if model == "tcnet":
            params |= {"tcn_depth": t.suggest_categorical("tcn_depth", [1, 2]),
                       "tcn_k": t.suggest_categorical("tcn_k", [3, 4, 6]), "tcn_dropout": dropout}
    elif model == "shallow":
        params = {"n_filters": t.suggest_categorical("n_filters", [20, 40, 60]),
                  "k_time": t.suggest_categorical("k_time", [13, 25, 37]),
                  "pool": t.suggest_categorical("pool", [35, 75]), "dropout": dropout}
    elif model == "conformer":
        params = {"emb": t.suggest_categorical("emb", [24, 40]), "depth": t.suggest_categorical("depth", [1, 2, 3]),
                  "heads": t.suggest_categorical("heads", [2, 4]), "k_time": t.suggest_categorical("k_time", [13, 25]),
                  "dropout": dropout}
    elif model == "jtnet":
        params = {"K": t.suggest_categorical("K", [4, 8, 16]), "down": t.suggest_categorical("down", [2, 4]),
                  "jitter_ms": t.suggest_categorical("jitter_ms", [0, 30, 60, 100]), "dropout": dropout}
    elif model == "tapnet":
        params = {"F1": t.suggest_categorical("F1", [4, 8]), "D": t.suggest_categorical("D", [2, 4]),
                  "F2": t.suggest_categorical("F2", [16, 32]), "heads": t.suggest_categorical("heads", [1, 2, 4]),
                  "dropout": dropout}
    else:
        raise ValueError(model)
    return params, lr, wd, aug


def storage_for(model):
    OUT.mkdir(parents=True, exist_ok=True)
    return JournalStorage(JournalFileBackend(str(OUT / f"{model}.journal")))


def sampler_seed(wid, n_before):
    # Each worker process needs its own sampler seed; with one shared seed the
    # forked workers would draw identical random settings. The seed also depends
    # on how many trials the study had when the chunk started: with the worker
    # number alone, a chunk that starts during the 10 random start-up trials
    # repeats the random draws of the chunk before it (this happened in the
    # TCNet search, trials 4-7).
    return SEED + wid + 1000 * n_before


def load_study(model, wid=0, n_before=0):
    return optuna.create_study(study_name=model, storage=storage_for(model), direction="maximize",
                               sampler=optuna.samplers.TPESampler(seed=sampler_seed(wid, n_before),
                                                                  constant_liar=True),
                               pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0),
                               load_if_exists=True)


def setting_key(t):
    return tuple(sorted(t.params.items()))


def duplicates(trials):
    """Numbers of trials whose setting repeats an earlier trial's."""
    seen, dup = set(), set()
    for t in sorted(trials, key=lambda t: t.number):
        k = setting_key(t)
        if t.params and k in seen:
            dup.add(t.number)
        seen.add(k)
    return dup


def worker(args):
    model, n_trials, deadline, orphans, wid, n_before = args
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    data = dl_data.load()
    study = load_study(model, wid, n_before)
    lock_path = OUT / f"{model}.lock"
    out_dir = OUT / model
    out_dir.mkdir(parents=True, exist_ok=True)
    orphans = list(orphans)
    while time.time() < deadline:
        if orphans:
            trial = optuna.trial.Trial(study, orphans.pop(0))     # Optuna has no public call to re-attach a trial
        else:
            with open(lock_path, "w") as lk:                      # count and ask atomically across workers
                fcntl.flock(lk, fcntl.LOCK_EX)
                started = study.get_trials(deepcopy=False, states=(TrialState.COMPLETE, TrialState.PRUNED,
                                                                     TrialState.RUNNING, TrialState.FAIL))
                if len(started) - len(duplicates(started)) >= n_trials:      # count distinct settings
                    return
                trial = study.ask()
        params, lr, wd, aug = space(model, trial)
        cfg = {"model": model, "params": params, "lr": lr, "wd": wd, "aug": aug, "seed": SEED}

        def report(epoch, val):
            if epoch == PRUNE_EPOCH:
                trial.report(val, epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()

        ckpt = CKPT / f"search_{model}_t{trial.number:03d}.pt"
        rec = {"trial": trial.number, "cfg": cfg}
        try:
            res, _, _ = train(cfg, data, report=report, ckpt_path=ckpt, deadline=deadline)
        except Interrupted:
            print(f"  [{model} w{wid}] trial {trial.number} paused at the deadline", flush=True)
            return
        except optuna.TrialPruned:
            if ckpt.exists():
                ckpt.unlink()
            study.tell(trial, state=TrialState.PRUNED)
            rec["state"] = "pruned"
            print(f"  [{model} w{wid}] trial {trial.number} pruned at epoch {PRUNE_EPOCH}", flush=True)
        except Exception as e:                                    # recorded, not hidden
            study.tell(trial, state=TrialState.FAIL)
            rec |= {"state": "fail", "error": repr(e)[:300]}
            print(f"  [{model} w{wid}] trial {trial.number} failed: {e!r}", flush=True)
        else:
            study.tell(trial, res["val_bal_acc"])
            rec |= {"state": "complete", **res}
            print(f"  [{model} w{wid}] trial {trial.number} val {res['val_bal_acc']:.4f} "
                  f"(best epoch {res['best_epoch']}/{res['epochs_run']}, {res['seconds']:.0f}s)", flush=True)
        (out_dir / f"trial_{trial.number:03d}.json").write_text(json.dumps(rec))


def summarize(model):
    study = load_study(model)
    trials = study.get_trials(deepcopy=False)
    dup = duplicates(trials)
    done = [t for t in trials if t.state == TrialState.COMPLETE and t.number not in dup]
    ranked = sorted(done, key=lambda t: -t.value)
    out = {"model": model, "n_trials": len(trials), "n_distinct": len(trials) - len(dup),
           "duplicates": sorted(dup),
           "states": {s.name: sum(t.state == s for t in trials) for s in TrialState},
           "ranked": [{"trial": t.number, "val_bal_acc": t.value, "params": t.params} for t in ranked],
           "note": "Validation set only. The test set is not in the Phase 2 cache."}
    (OUT.parent / f"search_{model}.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--minutes", type=float, default=105)
    args = ap.parse_args()
    deadline = time.time() + 60 * args.minutes

    dl_data.load()                                                # build the cache once, before the workers
    study = load_study(args.model)
    n_before = len(study.trials)
    # Trials left RUNNING by an earlier chunk (all of its processes have exited) are resumed.
    orphans = [t._trial_id for t in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,))]
    shares = [orphans[i::args.workers] for i in range(args.workers)]
    print(f"{args.model}: {len(study.trials)} trials so far, resuming {len(orphans)}", flush=True)
    ctx = mp.get_context("fork")
    with ctx.Pool(args.workers) as pool:
        pool.map(worker, [(args.model, args.trials, deadline, shares[i], i, n_before) for i in range(args.workers)])
    out = summarize(args.model)
    print(json.dumps({k: out[k] for k in ("n_trials", "n_distinct", "duplicates", "states")}), flush=True)
    for r in out["ranked"][:5]:
        print(f"  trial {r['trial']:3d} val {r['val_bal_acc']:.4f} {r['params']}", flush=True)


if __name__ == "__main__":
    main()
