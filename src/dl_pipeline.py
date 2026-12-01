"""Phase 2 driver: run whatever stage is next, for one chunk of time.

The environment used for this project stops a background job after 2 hours, so
Phase 2 runs as a series of chunks. Each call of this script finds the first unfinished stage, runs it
until it is done or the chunk is over, then moves to the next stage. Calling
it again later picks up where it stopped (every stage resumes from its files).

Order: search eegnet, tcnet, jtnet, shallow, tapnet, conformer -> seeds -> ablation -> variants ->
controls -> spectrogram. The analysis is run separately (dl_analyze.py).

Usage:
    python src/dl_pipeline.py --minutes 110
    python src/dl_pipeline.py --status
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
P2 = ROOT / "results" / "phase2"
LOGS = P2 / "logs"
N_TRIALS = 30
MODELS = ("eegnet", "tcnet", "jtnet", "shallow", "tapnet", "conformer")   # jtnet, tapnet: designed here
STAGES = [("search", m) for m in MODELS] + [("runs", s) for s in ("seeds", "ablation", "variants", "controls")] + [("spectro", None)]


def search_state(model):
    import optuna
    from optuna.trial import TrialState
    sys.path.insert(0, str(SRC))
    from dl_search import duplicates, load_study, summarize
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    journal = P2 / "search" / f"{model}.journal"
    if not journal.exists():
        return 0, 0
    trials = load_study(model).get_trials(deepcopy=False)
    ended = [t for t in trials if t.state in (TrialState.COMPLETE, TrialState.PRUNED, TrialState.FAIL)]
    finished = len(ended) - len(duplicates(ended))                  # distinct settings
    running = sum(t.state == TrialState.RUNNING for t in trials)
    if finished >= N_TRIALS and running == 0 and not (P2 / f"search_{model}.json").exists():
        summarize(model)
    return finished, running


def runs_left(stage):
    sys.path.insert(0, str(SRC))
    if stage == "spectro":
        from dl_spectro import CONDITIONS, SEEDS
        return sum(not (P2 / "runs" / f"spec_{c}_s{s}.json").exists() for c in CONDITIONS for s in SEEDS)
    import dl_runs
    return sum(not (P2 / "runs" / f"{j['id']}.json").exists() for j in dl_runs.jobs(stage))


def done(kind, arg):
    if kind == "search":
        finished, running = search_state(arg)
        return finished >= N_TRIALS and running == 0
    return runs_left("spectro" if kind == "spectro" else arg) == 0


def command(kind, arg, minutes, workers):
    py = sys.executable
    common = ["--workers", str(workers), "--minutes", f"{minutes:.1f}"]
    if kind == "search":
        return [py, str(SRC / "dl_search.py"), "--model", arg, "--trials", str(N_TRIALS)] + common, f"search_{arg}"
    if kind == "runs":
        return [py, str(SRC / "dl_runs.py"), "--stage", arg] + common, f"runs_{arg}"
    return [py, str(SRC / "dl_spectro.py")] + common, "spectro"


def status():
    for kind, arg in STAGES:
        name = arg or kind
        try:
            if kind == "search":
                f, r = search_state(arg)
                print(f"search {name:10s} finished {f}/{N_TRIALS}, running {r}")
            else:
                if not all(done("search", m) for m in MODELS):
                    print(f"{kind} {name:10s} waits for the searches")
                    continue
                print(f"{kind} {name:10s} runs left {runs_left('spectro' if kind == 'spectro' else arg)}")
        except Exception as e:                     # e.g. variants before the seeds stage is complete
            print(f"{kind} {name:10s} not ready ({type(e).__name__})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=110)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()
    if args.status:
        return status()
    deadline = time.time() + 60 * args.minutes
    LOGS.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONWARNINGS="ignore", PYTHONUNBUFFERED="1")
    for kind, arg in STAGES:
        if done(kind, arg):
            continue
        left = (deadline - time.time()) / 60
        if left < 5:
            break
        cmd, log = command(kind, arg, left, args.workers)
        print(f"[{time.strftime('%H:%M:%S')}] {log}: {left:.0f} min", flush=True)
        with open(LOGS / f"{log}.log", "a") as fh:
            fh.write(f"\n=== chunk {time.strftime('%Y-%m-%d %H:%M:%S')} ({left:.0f} min) ===\n")
            fh.flush()
            subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=ROOT, check=False)
        if not done(kind, arg):
            break                                   # the chunk ran out inside this stage
    print(f"[{time.strftime('%H:%M:%S')}] chunk over", flush=True)
    status()


if __name__ == "__main__":
    main()
