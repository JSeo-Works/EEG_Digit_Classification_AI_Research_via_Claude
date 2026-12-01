"""Phase 2: fixed-setting runs (seed repeats, input variants, controls).

Every run is one job with an id. A finished job writes
  results/phase2/runs/<id>.json      settings, learning curve, scores
  results/phase2/probs/<id>.npy      validation class probabilities (float16)
  results/phase2/models/<id>.pt      weights of the early-stopped model
and is skipped on the next call. A job cut off by the chunk deadline resumes
from its checkpoint.

Stages (run in this order; each needs the one before):
  seeds     top 3 settings of every model's search x seeds 1-5. Seed 0 was used
            in the search; fresh seeds give an estimate free of that seed-0 selection.
  ablation  the two models designed in this project, each at its best setting
            (5-seed mean), with the one idea it tests switched off: JTNet without
            latency jitter (or with 30 ms if its best has none), TAPNet with
            EEGNet's flatten readout instead of attention pooling; seeds 1-5
  variants  the best setting (highest 5-seed mean) on the input variants
  controls  shuffled labels, eye-movement removal and its 10-channel control,
            8 classes without the digits 7 and 5

Usage:
    python src/dl_runs.py --stage seeds --workers 4 --minutes 110
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import multiprocessing as mp
import time
import warnings

import numpy as np
import optuna
import torch

import dl_data
from dataset import ROOT
from dl_search import space
from dl_train import Interrupted, train

P2 = ROOT / "results" / "phase2"
CKPT = ROOT / "data" / "cache" / "phase2_ckpt"
MODELS = ("eegnet", "tcnet", "shallow", "conformer", "jtnet", "tapnet")
DESIGNED = ("jtnet", "tapnet")                     # designed in this project
SEEDS = (1, 2, 3, 4, 5)
TOP = 3
EIGHT_DIGITS = (0, 1, 2, 3, 4, 6, 8, 9)          # without 5 and 7

_BASE = None


def cfg_from(model, params, seed):
    p, lr, wd, aug = space(model, optuna.trial.FixedTrial(params))
    return {"model": model, "params": p, "lr": lr, "wd": wd, "aug": aug, "seed": seed}


def candidates():
    """(model, trial, params) for the top settings of every finished search."""
    out = []
    for m in MODELS:
        f = P2 / f"search_{m}.json"
        if f.exists():
            out += [(m, r["trial"], r["params"]) for r in json.loads(f.read_text())["ranked"][:TOP]]
    return out


def seed_summary():
    """Mean and spread over seeds for every (model, trial) of the seeds stage."""
    rows = {}
    for f in (P2 / "runs").glob("seed_*.json"):
        r = json.loads(f.read_text())
        rows.setdefault((r["job"]["model"], r["job"]["trial"]), []).append(r["val_bal_acc"])
    return {k: {"mean": float(np.mean(v)), "sd": float(np.std(v)), "min": float(np.min(v)), "n": len(v)}
            for k, v in rows.items()}


def best_setting(model=None):
    s = {k: v for k, v in seed_summary().items() if v["n"] == len(SEEDS) and model in (None, k[0])}
    (m, t), _ = max(s.items(), key=lambda kv: kv[1]["mean"])
    params = next(p for mm, tt, p in candidates() if (mm, tt) == (m, t))
    return m, t, params


def jobs(stage):
    out = []
    if stage == "seeds":
        for m, t, params in candidates():
            for s in SEEDS:
                out.append({"id": f"seed_{m}_t{t:03d}_s{s}", "model": m, "trial": t, "variant": "full",
                            "cfg": cfg_from(m, params, s)})
        return out
    if stage == "ablation":
        for m in DESIGNED:
            _, t, params = best_setting(m)
            for s in SEEDS:
                cfg = cfg_from(m, params, s)
                if m == "jtnet":
                    cfg["params"]["jitter_ms"] = 0 if cfg["params"]["jitter_ms"] else 30
                else:
                    cfg["params"]["readout"] = "flatten"
                out.append({"id": f"abl_{m}_t{t:03d}_s{s}", "model": m, "trial": t, "variant": "full", "cfg": cfg})
        return out
    m, t, params = best_setting()
    if stage == "variants":
        for v in ("window", "occtemp", "frontal"):
            for s in SEEDS:
                out.append({"id": f"var_{v}_{m}_t{t:03d}_s{s}", "model": m, "trial": t, "variant": v,
                            "cfg": cfg_from(m, params, s)})
    elif stage == "controls":
        for v, seeds in (("shuffle", SEEDS[:2]), ("ocular", SEEDS), ("ten_raw", SEEDS), ("eight", SEEDS)):
            for s in seeds:
                cfg = cfg_from(m, params, s)
                if v == "eight":
                    cfg["n_classes"] = len(EIGHT_DIGITS)
                out.append({"id": f"ctl_{v}_{m}_t{t:03d}_s{s}", "model": m, "trial": t, "variant": v, "cfg": cfg})
    else:
        raise ValueError(stage)
    return out


def make_data(variant, seed, base):
    d = dict(base)
    if variant == "full":
        return d
    if variant == "window":
        for p in ("fit", "stop", "val"):
            d[f"X_{p}"] = np.ascontiguousarray(dl_data.select(d[f"X_{p}"], window_ms=dl_data.RESPONSE_WINDOW_MS))
    elif variant in ("occtemp", "frontal", "ten_raw"):
        chans = {"occtemp": dl_data.OCCIPITOTEMPORAL, "frontal": dl_data.FRONTAL,
                 "ten_raw": [c for c in dl_data.CH if c not in ("F7", "F8", "AF3", "AF4")]}[variant]
        for p in ("fit", "stop", "val"):
            d[f"X_{p}"] = np.ascontiguousarray(dl_data.select(d[f"X_{p}"], channels=chans))
    elif variant == "ocular":
        d, _, _ = dl_data.remove_ocular(d)
    elif variant == "eight":
        remap = np.full(10, -1)
        remap[list(EIGHT_DIGITS)] = np.arange(len(EIGHT_DIGITS))
        for p in ("fit", "stop", "val"):
            keep = np.isin(d[f"y_{p}"], EIGHT_DIGITS)
            d[f"X_{p}"], d[f"y_{p}"] = d[f"X_{p}"][keep], remap[d[f"y_{p}"][keep]]
    elif variant == "shuffle":
        rng = np.random.default_rng(1000 + seed)          # training labels only; validation keeps its labels
        d["y_fit"], d["y_stop"] = rng.permutation(d["y_fit"]), rng.permutation(d["y_stop"])
    else:
        raise ValueError(variant)
    return d


def run_job(args):
    job, deadline = args
    if time.time() > deadline:                                    # left for the next chunk
        return job["id"], "not started", None
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    data = make_data(job["variant"], job["cfg"]["seed"], _BASE)
    try:
        res, pv, state = train(job["cfg"], data, ckpt_path=CKPT / f"{job['id']}.pt", deadline=deadline)
    except Interrupted:
        return job["id"], "paused", None
    res["job"] = {k: job[k] for k in ("id", "model", "trial", "variant")}
    res["channels"] = int(data["X_fit"].shape[1])
    res["samples"] = int(data["X_fit"].shape[2])
    for sub in ("runs", "probs", "models"):
        (P2 / sub).mkdir(parents=True, exist_ok=True)
    np.save(P2 / "probs" / f"{job['id']}.npy", pv.astype(np.float16))
    torch.save(state, P2 / "models" / f"{job['id']}.pt")
    (P2 / "runs" / f"{job['id']}.json").write_text(json.dumps(res))
    return job["id"], "done", res["val_bal_acc"]


def main():
    global _BASE
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["seeds", "ablation", "variants", "controls"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--minutes", type=float, default=110)
    args = ap.parse_args()
    deadline = time.time() + 60 * args.minutes
    todo = [j for j in jobs(args.stage) if not (P2 / "runs" / f"{j['id']}.json").exists()]
    print(f"{args.stage}: {len(todo)} runs to do", flush=True)
    if not todo:
        return
    _BASE = dl_data.load()                                         # shared with the forked workers
    # Longest first, so the slow models do not end up alone at the end of a chunk.
    todo.sort(key=lambda j: j["model"] not in ("shallow", "conformer"))
    with mp.get_context("fork").Pool(args.workers) as pool:
        for jid, status, score in pool.imap_unordered(run_job, [(j, deadline) for j in todo]):
            print(f"  {jid}: {status}" + (f" val {score:.4f}" if score is not None else ""), flush=True)


if __name__ == "__main__":
    main()
