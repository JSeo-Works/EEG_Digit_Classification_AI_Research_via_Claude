"""Follow-up: does the random row split inflate the score once the CNN memorizes?

Phase 2 found that the spectrogram CNN did not gain from the leaky random row
split, and that its training loss barely left chance (it did not memorize).
Hypothesis: the leak turns into accuracy only for a model that memorizes the
training rows (as 1-nearest-neighbour did in Phase 1: 48.6%).

Reduced design (validation region only; the test set is not used):
  trials     3,000 training trials (random sample of the Phase 2 fit trials, seed 0)
             and 1,000 validation trials (random sample, seed 0)
  row_clean  train on the 42,000 channel rows of the 3,000 training trials,
             evaluate on the 14,000 rows of the 1,000 validation trials
  row_random pool the 56,000 rows of all 4,000 trials, shuffle (seed 0),
             train on 42,000 rows and evaluate on the other 14,000 (siblings straddle)
  model      the Phase 2 SpectrogramCNN, width 32, built to memorize: no dropout,
             no weight decay, 100 epochs, no early stopping, Adam 1e-3 cosine
  seeds      1 and 2 per condition (4 jobs in parallel, 1 thread each)
  reference  1-nearest-neighbour on the same standardized rows, both conditions

Each epoch logs training loss, training accuracy (fixed 5,000 training rows) and
evaluation accuracy. Checkpoints allow resuming an interrupted run.
The protocol was written down before the run.

Usage:
    python src/spectro_long.py --minutes 110      # repeat until all jobs are done
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import multiprocessing as mp
import time

import numpy as np
import torch
import torch.nn.functional as F

import dl_data
from dataset import ROOT
from dl_models import build
from dl_spectro import spectrogram
from dl_train import bal_acc

OUT = ROOT / "results" / "extra"
CKPT = ROOT / "data" / "cache" / "spectro_long_ckpt"
N_TRAIN, N_EVAL = 3000, 1000
EPOCHS, BATCH, LR = 100, 256, 1e-3
CONDITIONS, SEEDS = ("row_clean", "row_random"), (1, 2)
_D = {}


def make_data():
    base = dl_data.load()
    rng = np.random.default_rng(0)
    ti = np.sort(rng.choice(len(base["y_fit"]), N_TRAIN, replace=False))
    vi = np.sort(rng.choice(len(base["y_val"]), N_EVAL, replace=False))
    S_tr = spectrogram(base["X_fit"][ti]).reshape(-1, 1, 17, 28)
    S_ev = spectrogram(base["X_val"][vi]).reshape(-1, 1, 17, 28)
    y_tr, y_ev = np.repeat(base["y_fit"][ti], 14), np.repeat(base["y_val"][vi], 14)
    out = {"row_clean": (S_tr, y_tr, S_ev, y_ev)}
    Xall, yall = np.concatenate([S_tr, S_ev]), np.concatenate([y_tr, y_ev])
    perm = np.random.default_rng(0).permutation(len(yall))
    a = len(y_tr)
    out["row_random"] = (Xall[perm[:a]], yall[perm[:a]], Xall[perm[a:]], yall[perm[a:]])
    for c, (Xt, yt, Xe, ye) in out.items():                   # scale per frequency with training rows
        mu = Xt.mean(axis=(0, 3), keepdims=True)
        sd = Xt.std(axis=(0, 3), keepdims=True) + 1e-6
        out[c] = (((Xt - mu) / sd).astype(np.float32), yt.astype(np.int64),
                  ((Xe - mu) / sd).astype(np.float32), ye.astype(np.int64))
    return out


def predict(model, X):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(torch.from_numpy(X[i:i + 2048])).argmax(1) for i in range(0, len(X), 2048)]).numpy()


def run_job(args):
    cond, seed, deadline = args
    jid = f"{cond}_s{seed}"
    torch.set_num_threads(1)
    Xt, yt, Xe, ye = _D[cond]
    torch.manual_seed(seed)
    model = build("spectro", 1, 28, 10, width=32, dropout=0.0)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    gen = torch.Generator().manual_seed(seed)
    hist, start = [], 0
    ck = CKPT / f"{jid}.pt"
    if ck.exists():
        s = torch.load(ck, weights_only=False)      # this script's own resume checkpoint (optimizer state included)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        gen.set_state(s["gen"]); hist, start = s["hist"], s["epoch"]
    probe = np.random.default_rng(seed).choice(len(yt), 5000, replace=False)
    Xt_t, yt_t = torch.from_numpy(Xt), torch.from_numpy(yt)
    for epoch in range(start, EPOCHS):
        if time.time() > deadline:
            return jid, "paused", epoch
        t0 = time.time()
        model.train()
        order = torch.randperm(len(yt), generator=gen)
        tot, n = 0.0, 0
        for i in range(0, len(order), BATCH):
            b = order[i:i + BATCH]
            loss = F.cross_entropy(model(Xt_t[b]), yt_t[b])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(b); n += len(b)
        sched.step()
        hist.append({"epoch": epoch + 1, "train_loss": tot / n,
                     "train_acc": float((predict(model, Xt[probe]) == yt[probe]).mean()),
                     "eval_bal_acc": bal_acc(ye, predict(model, Xe), 10), "seconds": round(time.time() - t0, 1)})
        CKPT.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "gen": gen.get_state(), "hist": hist, "epoch": epoch + 1}, ck)
    (OUT / f"spectro_long_{jid}.json").write_text(json.dumps({"job": jid, "history": hist}))
    return jid, "done", EPOCHS


def knn_reference(data):
    from sklearn.neighbors import KNeighborsClassifier
    out = {}
    for c, (Xt, yt, Xe, ye) in data.items():
        m = KNeighborsClassifier(n_neighbors=1, algorithm="brute", n_jobs=4).fit(Xt.reshape(len(Xt), -1), yt)
        out[c] = bal_acc(ye, m.predict(Xe.reshape(len(Xe), -1)), 10)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=110)
    args = ap.parse_args()
    deadline = time.time() + 60 * args.minutes
    OUT.mkdir(parents=True, exist_ok=True)
    _D.update(make_data())
    for c, (Xt, yt, Xe, ye) in _D.items():
        print(f"{c}: train {Xt.shape} eval {Xe.shape}", flush=True)
    knn_file = OUT / "spectro_long_knn.json"
    if not knn_file.exists():
        knn = knn_reference(_D)
        knn_file.write_text(json.dumps(knn))
        print("1-NN:", knn, flush=True)
    todo = [(c, s, deadline) for c in CONDITIONS for s in SEEDS
            if not (OUT / f"spectro_long_{c}_s{s}.json").exists()]
    with mp.get_context("fork").Pool(len(todo) or 1) as pool:
        for jid, status, ep in pool.imap_unordered(run_job, todo):
            print(f"  {jid}: {status} (epoch {ep})", flush=True)


if __name__ == "__main__":
    main()
