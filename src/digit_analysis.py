"""Why are some digits decoded much better than others?

Uses the training set for waveforms and train -> validation for decoding. No
EEG from the test region is used; the digit-order statistics (part 2) use the
labels of all digit trials.

1. Per-digit average waveform against the average of all digits.
2. How unevenly digits follow one another in the recording.
3. Can the *previous* or the *next* trial's digit be decoded from the current
   trial? If the previous digit were decodable, part of the result could be
   carry-over combined with the uneven digit order.

Writes results/digit_analysis_<device>.json and a figure.

Usage:
    python src/digit_analysis.py --device EP
"""

import argparse
import json

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import f_classif

import plotstyle
from dataset import CHANNELS, ROOT, SFREQ, detrend_trials, load_events
from screen import benjamini_hochberg, drop_near_duplicates, fit_scaler
from split import make_split

SHOW = {"EP": ["F8", "FC6", "O1", "O2"]}


def bal_acc(y, pred, n_classes=10):
    hit = np.bincount(y[pred == y], minlength=n_classes)
    return float((hit / np.bincount(y, minlength=n_classes)).mean())


def decode(Ftr, ltr, Fva, lva, top_k=50):
    kept = drop_near_duplicates(Ftr)
    Fs, p = f_classif(Ftr[:, kept], ltr)
    passed = benjamini_hochberg(p)
    rank = np.argsort(-Fs)
    cols = kept[rank[passed[rank]][:top_k]]
    if len(cols) == 0:
        return {"n_passing_fdr": 0, "val_bal_acc": None}
    m = LinearDiscriminantAnalysis().fit(Ftr[:, cols], ltr)
    return {"n_passing_fdr": int(passed.sum()), "val_bal_acc": bal_acc(lva, m.predict(Fva[:, cols]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="EP")
    args = ap.parse_args()
    dev, sf, chans = args.device, SFREQ[args.device], CHANNELS[args.device]
    plt = plotstyle.apply()

    data = load_events(dev, digits_only=True)
    y, order = data["y"], data["order"]
    sets, _ = make_split(y, order)
    tr, va = sets["train"], sets["val"]
    rep = {"device": dev, "note": "Waveforms and decoding use training and validation trials only. The digit-order statistics use "
                               "the labels of all digit trials, test region included; no EEG from the test "
                               "region is used."}

    # --- 1. Per-digit average waveforms (training set) -------------------------
    X = detrend_trials(data["X"][tr])
    ytr = y[tr]
    grand = X.mean(0)
    means = np.stack([X[ytr == c].mean(0) for c in range(10)])           # (10, channels, samples)
    dev_from_grand = means - grand
    sem = X.std(0).mean() / np.sqrt(len(ytr) / 10)
    rep["waveform_deviation_rms_uv"] = {str(c): float(np.sqrt((dev_from_grand[c] ** 2).mean())) for c in range(10)}
    rep["waveform_noise_floor_uv"] = float(sem)
    per_channel = np.sqrt((dev_from_grand ** 2).mean(-1))                # (10, channels)
    rep["waveform_deviation_rms_by_channel_uv"] = {
        ch: {str(c): float(per_channel[c, i]) for c in range(10)} for i, ch in enumerate(chans)}

    # --- 2. Digit order ---------------------------------------------------------
    adjacent = np.flatnonzero(np.diff(order) == 1)                       # consecutive digit trials
    T = np.zeros((10, 10), int)
    np.add.at(T, (y[adjacent], y[adjacent + 1]), 1)
    P = T / T.sum(1, keepdims=True)
    rep["digit_order"] = {
        "transition_probability": P.round(4).tolist(),
        "max_transition_probability": float(P.max()), "min_transition_probability": float(P.min()),
        "next_minus_current_mod10_share": [float(np.mean((y[adjacent + 1] - y[adjacent]) % 10 == k)) for k in range(10)],
        # Accuracy of guessing the next digit from the current one with the best fixed rule.
        "accuracy_predicting_digit_from_previous_digit": float(P.max(1).mean()),
    }

    # --- 3. Decode previous / current / next digit from the current trial ------
    d = np.load(ROOT / "data" / "features" / f"{dev}_loop1.npz")
    F = d["F"]
    prev_lab = np.full(len(y), -1); next_lab = np.full(len(y), -1)
    prev_lab[adjacent + 1] = y[adjacent]
    next_lab[adjacent] = y[adjacent + 1]
    scale = fit_scaler(F[tr])
    rep["decode_from_current_trial"] = {}
    for name, lab in (("current digit", y), ("previous digit", prev_lab), ("next digit", next_lab)):
        a, b = tr[lab[tr] >= 0], va[lab[va] >= 0]
        rep["decode_from_current_trial"][name] = decode(scale(F[a]), lab[a], scale(F[b]), lab[b])
        print(name, rep["decode_from_current_trial"][name], flush=True)

    (ROOT / "results" / f"digit_analysis_{dev}.json").write_text(json.dumps(rep, indent=1))

    # --- Figure: per-digit waveforms, strongest two digits highlighted ---------
    strongest = sorted(range(10), key=lambda c: -rep["waveform_deviation_rms_uv"][str(c)])[:2]
    show = [c for c in SHOW.get(dev, chans[:4]) if c in chans]
    t = np.arange(X.shape[-1]) / sf * 1000
    fig, axes = plt.subplots(1, len(show), figsize=(3.1 * len(show), 3.4), sharey=True)
    for ax, ch in zip(np.atleast_1d(axes), show):
        i = chans.index(ch)
        for c in range(10):
            if c not in strongest:
                ax.plot(t, dev_from_grand[c, i], color=plotstyle.NEUTRAL, lw=1, alpha=0.7)
        for k, c in enumerate(strongest):
            ax.plot(t, dev_from_grand[c, i], color=plotstyle.SERIES[k], lw=2)
            j = np.abs(dev_from_grand[c, i]).argmax()
            ax.annotate(f"digit {c}", (t[j], dev_from_grand[c, i, j]), textcoords="offset points",
                        xytext=(4, 6 if dev_from_grand[c, i, j] > 0 else -12), color=plotstyle.TEXT, fontsize=9)
        ax.axhline(0, color=plotstyle.GRID, lw=1)
        ax.set_title(ch)
        ax.set_xlabel("Time from trial start (ms)")
    np.atleast_1d(axes)[0].set_ylabel("Digit average minus all-digit average (µV)")
    fig.suptitle(f"{dev}: how each digit's average waveform differs (training set; grey = other digits)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=plotstyle.TEXT)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / f"digit_waveforms_{dev}.png"); plt.close(fig)

    print({k: round(v, 3) for k, v in rep["waveform_deviation_rms_uv"].items()}, "noise", round(sem, 3))
    print("next-current mod 10:", np.round(rep["digit_order"]["next_minus_current_mod10_share"], 3))
    print("predict from previous digit:", round(rep["digit_order"]["accuracy_predicting_digit_from_previous_digit"], 4))


if __name__ == "__main__":
    main()
