"""Figure: memorizing spectrogram CNN, clean vs random row split.

Reads results/extra/spectro_long_*.json and spectro_long_knn.json.
Writes results/extra/spectro_long_EP.png and results/extra/spectro_long_EP.json (summary).

Usage:
    python src/plot_spectro_long.py
"""

import json

import numpy as np

import plotstyle
from dataset import ROOT

EXTRA = ROOT / "results" / "extra"


def main():
    plt = plotstyle.apply()
    S = plotstyle.SERIES
    knn = json.loads((EXTRA / "spectro_long_knn.json").read_text())
    runs = {c: [json.loads((EXTRA / f"spectro_long_{c}_s{s}.json").read_text())["history"] for s in (1, 2)]
            for c in ("row_clean", "row_random")}
    summ = {"note": "Validation region only. Final epoch (100), mean of seeds 1 and 2.", "knn_1nn": knn}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    for c, col, lab in (("row_clean", S[0], "split by trial"), ("row_random", S[1], "random row split (leaky)")):
        ep = np.array([h["epoch"] for h in runs[c][0]])
        tr = np.mean([[h["train_acc"] for h in r] for r in runs[c]], 0)
        ev = np.mean([[h["eval_bal_acc"] for h in r] for r in runs[c]], 0)
        a1.plot(ep, 100 * tr, color=col, label=lab)
        a2.plot(ep, 100 * ev, color=col, label=f"CNN, {lab}")
        summ[c] = {"train_acc": float(tr[-1]), "eval_bal_acc": float(ev[-1]),
                   "eval_bal_acc_by_seed": [r[-1]["eval_bal_acc"] for r in runs[c]],
                   "train_loss": float(np.mean([r[-1]["train_loss"] for r in runs[c]]))}
    a2.axhline(100 * knn["row_random"], color=S[1], ls="--", lw=1.2, label="1-nearest neighbour, random row split")
    a2.axhline(100 * knn["row_clean"], color=S[0], ls="--", lw=1.2, label="1-nearest neighbour, split by trial")
    for ax in (a1, a2):
        ax.axhline(10, color=plotstyle.TEXT_SECONDARY, lw=1, ls=":")
        ax.set_xlabel("Epoch")
    a1.set_ylabel("Training accuracy (%)"); a1.set_title("The CNN partly memorizes its training rows")
    a2.set_ylabel("Held-out balanced accuracy (%)"); a2.set_title("…but the leak barely pays off for it")
    a1.legend(loc="upper left"); a2.set_ylim(5, 36); a2.legend(loc="center right", fontsize=8)
    fig.tight_layout()
    fig.savefig(EXTRA / "spectro_long_EP.png"); plt.close(fig)
    summ["gap_pt"] = round(100 * (summ["row_random"]["eval_bal_acc"] - summ["row_clean"]["eval_bal_acc"]), 2)
    (EXTRA / "spectro_long_EP.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
