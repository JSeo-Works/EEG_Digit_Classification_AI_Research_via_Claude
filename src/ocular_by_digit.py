"""Eye-movement control, per digit: validation recall of LDA and TAPNet with and without the eye channels.

Reads the validation probabilities written by ocular_lda.py (LDA) and by the
Phase 2 runs (TAPNet, search trial 19, seeds 1-5, float16). Writes results/extra/ocular_by_digit_EP.json.

Usage:
    python src/ocular_by_digit.py
"""

import json

import numpy as np

from dataset import ROOT, load_events
from split import make_split

EXTRA = ROOT / "results" / "extra"
PROBS = ROOT / "results" / "phase2" / "probs"
TAP = {"full14": "seed_tapnet_t019", "ten_raw": "ctl_ten_raw_tapnet_t019", "ocular": "ctl_ocular_tapnet_t019"}


def recall(y, pred):
    return [float(((pred == y) & (y == k)).sum() / (y == k).sum()) for k in range(10)]


def main():
    d = load_events("EP", digits_only=True)
    sets, _ = make_split(d["y"], d["order"])
    y = d["y"][sets["val"]]
    out = {"note": "Validation recall by digit (fraction). TAPNet: mean over seeds 1-5.", "lda": {}, "tapnet": {}}
    for c in TAP:
        out["lda"][c] = recall(y, np.load(EXTRA / f"ocular_lda_val_proba_{c}.npy").argmax(1))
        out["tapnet"][c] = np.mean([recall(y, np.load(PROBS / f"{TAP[c]}_s{s}.npy").argmax(1))
                                    for s in range(1, 6)], 0).tolist()
    (EXTRA / "ocular_by_digit_EP.json").write_text(json.dumps(out, indent=1))
    for m in ("lda", "tapnet"):
        for c in TAP:
            print(m, c.ljust(8), [round(100 * v, 1) for v in out[m][c]])


if __name__ == "__main__":
    main()
