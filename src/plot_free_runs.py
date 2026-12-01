"""Figure: four AI-alone runs vs this project, on the validation set.

Reads results/extra/free_scores_EP.json, results/extra/free_runs_reported_EP.json
and results/phase2/summary_EP.json.
Writes results/extra/free_runs_EP.png.

Usage:
    python src/plot_free_runs.py
"""

import json

import numpy as np

import plotstyle
from dataset import ROOT

def main():
    plt = plotstyle.apply()
    S = plotstyle.SERIES
    free = json.loads((ROOT / "results" / "extra" / "free_scores_EP.json").read_text())["runs"]
    summ = json.loads((ROOT / "results" / "phase2" / "summary_EP.json").read_text())
    rep = json.loads((ROOT / "results" / "extra" / "free_runs_reported_EP.json").read_text())["runs"]
    rows = []
    for r in ("1", "2", "3", "4"):
        kind = "neutral" if rep[r]["prompt"] == "neutral" else '"80% or more"'
        label = "AI alone, run " + r + " (" + kind + ", " + str(rep[r]["duration_min"]) + " min)"
        rows.append((label, free[r]["bal_acc"], free[r]["ci95"], rep[r]["self_reported_accuracy"], S[1]))
    rows.sort(key=lambda t: t[1])
    rows += [("This project (5 days), Phase 1 LDA", summ["phase1_best_val"], None, None, plotstyle.NEUTRAL),
             ("This project (5 days), TAPNet 5-seed ensemble", summ["seed_ensemble_val_bal_acc"], None, None, S[0])]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, v, ci, own, col) in zip(y, rows):
        ax.barh(yi, 100 * v, height=0.6, color=col)
        if ci:
            ax.errorbar(100 * v, yi, xerr=[[100 * (v - ci[0])], [100 * (ci[1] - v)]], color=plotstyle.TEXT, lw=1, capsize=3)
        if own is not None:
            ax.plot(100 * own, yi, marker="D", ms=6, color="white", mec=plotstyle.TEXT, mew=1.2, zorder=3)
        ax.text(100 * (ci[1] if ci else v) + 0.4, yi, f"{100 * v:.1f}%", va="center", fontsize=9, color=plotstyle.TEXT)
    ax.axvline(10, color=plotstyle.TEXT_SECONDARY, lw=1, ls=":")
    ax.set_yticks(y, [r[0] for r in rows]); ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 27)
    ax.set_xlabel("Validation balanced accuracy (%), unseen by the AI runs; chance 10%")
    ax.set_title("AI alone vs this project, same training data")
    ax.plot([], [], marker="D", ls="", ms=6, color="white", mec=plotstyle.TEXT, mew=1.2, label="the run's own reported number")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), borderaxespad=0.2)
    fig.savefig(ROOT / "results" / "extra" / "free_runs_EP.png"); plt.close(fig)


if __name__ == "__main__":
    main()
