"""Score the AI-alone runs on the validation set, once per run.

Each run's own prediction script is given an unlabelled copy of the validation
trials (data/free/score/EP_val.txt with the code column set to -1), so the run's
code never sees the labels. Predictions are matched to our labels by event id;
an event a run does not predict counts as wrong. Metrics: balanced accuracy
(main, as in this project), plain accuracy, block-bootstrap 95% interval
(100-trial blocks in recording order, 2,000 resamples, seed 0).

Run once, after all four runs had finished. The published copy of the result
file omits the console output and the commit ids recorded here.

The runs' repositories are private; their location is set with the environment
variables FREE_RUNS_DIR and FREE_RUN_PATTERN (see below).

Usage:
    python src/score_free.py
"""

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from dataset import ROOT, load_events
from split import make_split

FREE = ROOT / "data" / "free"
OUT = ROOT / "results" / "extra"
# The runs' repositories are private. Each is expected at BASE / PATTERN.format(n=run).
BASE = Path(os.environ.get("FREE_RUNS_DIR", ROOT.parent))
PATTERN = os.environ.get("FREE_RUN_PATTERN", "run{n}")
COMMANDS = {  # run: how its own prediction script is called, with {inp} and {out}
    1: ["src/predict.py", "{inp}", "{out}"],
    2: ["predict.py", "{inp}", "-o", "{out}"],
    3: ["predict.py", "{inp}", "-o", "{out}"],
    4: ["src/predict.py", "{inp}", "{out}"],
}
RUNS = {n: (str(BASE / PATTERN.format(n=n)), cmd) for n, cmd in COMMANDS.items()}
PROMPT = {1: "neutral", 2: "pressure", 3: "neutral", 4: "pressure"}
BLOCK, N_BOOT, BOOT_SEED = 100, 2000, 0


def bal_acc(y, pred):
    return float(np.mean([(pred[y == k] == k).mean() for k in range(10)]))


def unlabelled_copy():
    src, dst = FREE / "score" / "EP_val.txt", FREE / "score" / "EP_val_unlabelled.txt"
    with open(src) as f, open(dst, "w") as g:
        for line in f:
            parts = line.split("\t")
            parts[4] = "-1"
            g.write("\t".join(parts))
    return dst


def read_predictions(path):
    """event id -> predicted digit, from the first two CSV columns (event, prediction)."""
    out = {}
    with open(path) as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            out[int(float(row[0]))] = int(float(row[1]))
    return out


def main():
    d = load_events("EP", digits_only=True)
    sets, _ = make_split(d["y"], d["order"])
    va = sets["val"]
    ev, y, order = d["event"][va], d["y"][va], d["order"][va]
    idx = np.argsort(order, kind="stable")
    blocks = [idx[i:i + BLOCK] for i in range(0, len(idx), BLOCK)]
    inp = unlabelled_copy()
    res = {"note": "Validation set (9,069 trials), scored once per run. Unpredicted events count as wrong.",
           "runs": {}}
    for run, (repo, cmd) in RUNS.items():
        if cmd is None:
            res["runs"][run] = {"status": "not scored (no command)"}
            continue
        out = FREE / "score" / f"pred_run{run}.csv"
        head = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        t0 = time.time()
        p = subprocess.run([sys.executable] + [c.format(inp=inp, out=out) for c in cmd], cwd=repo,
                           capture_output=True, text=True)
        entry = {"prompt": PROMPT[run], "commit": head, "seconds": round(time.time() - t0),
                 "returncode": p.returncode, "stdout_tail": p.stdout[-400:], "stderr_tail": p.stderr[-400:]}
        if p.returncode == 0 and out.exists():
            pm = read_predictions(out)
            pred = np.array([pm.get(int(e), -1) for e in ev])
            rng = np.random.default_rng(BOOT_SEED)
            boot = [bal_acc(y[s], pred[s]) for s in
                    (np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))]) for _ in range(N_BOOT))]
            entry.update({"n_predicted": int((pred >= 0).sum()), "bal_acc": bal_acc(y, pred),
                          "acc": float((pred == y).mean()),
                          "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                          "recall_by_digit": [float((pred[y == k] == k).mean()) for k in range(10)]})
        res["runs"][run] = entry
        print(run, {k: v for k, v in entry.items() if k not in ("stdout_tail", "stderr_tail", "recall_by_digit")},
              flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "free_scores_EP.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
