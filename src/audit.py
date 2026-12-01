"""Label-free audit of the processed events of one device.

Checks, all without using the digit labels:
  1. duplicated trials (identical signals stored under different events)
  2. whether the trial start looks like stimulus onset (grand-average waveform)
  3. signal quality (amplitude range, flat or extreme trials)
  4. how the signal scale changes along the recording

Writes results/audit_<device>.json and two figures.

Usage:
    python src/audit.py --device EP
"""

import argparse
import hashlib
import json
from collections import Counter

import numpy as np

import plotstyle
from dataset import CHANNELS, ROOT, SFREQ, detrend_trials, load_events

# Two channel sets to contrast in the grand-average figure, per device.
POSTERIOR = {"EP": ["O1", "O2", "P7", "P8"], "IN": ["PZ"], "MU": ["TP9", "TP10"], "MW": ["FP1"]}
FRONTAL = {"EP": ["AF3", "AF4", "F7", "F8"], "IN": ["AF3", "AF4"], "MU": ["FP1", "FP2"], "MW": []}


def duplicates(X):
    """Exact duplicates of whole trials and of single channel signals."""
    trial_hash = [hashlib.blake2b(x.tobytes(), digest_size=12).digest() for x in X]
    counts = Counter(trial_hash)
    dup_trials = sum(c - 1 for c in counts.values() if c > 1)

    # A channel signal reused in a *different* event would also be a leak.
    seen, dup_channels, flat_channels = {}, 0, 0
    for i, x in enumerate(X):
        for c in range(x.shape[0]):
            if np.ptp(x[c]) == 0:
                flat_channels += 1
                continue
            h = hashlib.blake2b(x[c].tobytes(), digest_size=12).digest()
            if h in seen and seen[h] != i:
                dup_channels += 1
            else:
                seen[h] = i
    return {"duplicate_trials": int(dup_trials),
            "duplicate_channel_signals_across_events": int(dup_channels),
            "flat_channel_signals": int(flat_channels)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="EP")
    args = ap.parse_args()
    dev, sf, chans = args.device, SFREQ[args.device], CHANNELS[args.device]
    plt = plotstyle.apply()

    data = load_events(dev, digits_only=True)
    X_raw, order = data["X"], data["order"]
    n, n_ch, n_t = X_raw.shape
    rep = {"device": dev, "n_digit_events": int(n), "n_channels": n_ch, "n_samples": n_t}

    rep["duplicates"] = duplicates(X_raw)

    X = detrend_trials(X_raw)
    t_ms = np.arange(n_t) / sf * 1000

    # --- 2. Grand average over all digit trials (label-free) -----------------
    grand = X.mean(axis=0)                      # (channels, samples)
    sem = X.std(axis=0) / np.sqrt(n)
    # Reference: averages of random halves show how much of the shape is noise.
    rng = np.random.default_rng(0)
    half = rng.permutation(n)[: n // 2]
    mask = np.zeros(n, bool); mask[half] = True
    split_r = [float(np.corrcoef(X[mask, c].mean(0), X[~mask, c].mean(0))[0, 1]) for c in range(n_ch)]
    early = t_ms <= 600
    rep["grand_average"] = {
        ch: {"peak_abs_uv_first_600ms": float(np.abs(grand[i, early]).max()),
             "peak_latency_ms": float(t_ms[early][np.abs(grand[i, early]).argmax()]),
             "sem_uv_median": float(np.median(sem[i])),
             "split_half_r": split_r[i]}
        for i, ch in enumerate(chans)}

    # --- 3. Signal quality ----------------------------------------------------
    ptp = np.ptp(X, axis=2)                     # (events, channels)
    raw_mean = X_raw.mean(axis=2)
    pct = [1, 25, 50, 75, 99, 99.9]
    rep["quality"] = {
        "peak_to_peak_uv_percentiles": {str(p): float(np.percentile(ptp, p)) for p in pct},
        "events_with_any_channel_ptp_over_500uv": int((ptp.max(axis=1) > 500).sum()),
        "events_with_any_channel_ptp_over_1000uv": int((ptp.max(axis=1) > 1000).sum()),
        "dc_offset_uv_percentiles": {str(p): float(np.percentile(raw_mean, p)) for p in pct},
        "non_finite_values": int((~np.isfinite(X_raw)).sum()),
    }

    # --- 4. Scale along the recording ----------------------------------------
    logvar = np.log(X.var(axis=2) + 1e-9)       # (events, channels)
    segs = np.array_split(np.arange(n), 20)
    seg_med = np.array([np.median(logvar[s], axis=0) for s in segs])   # (20, channels)
    seg_pos = np.array([order[s].mean() for s in segs]) / order.max()
    spread = seg_med.max(axis=0) - seg_med.min(axis=0)
    # Ratio of typical signal variance, last 30% of the recording vs first 70%.
    cut = int(0.7 * n)
    late_vs_early = np.exp(np.median(logvar[cut:], axis=0) - np.median(logvar[:cut], axis=0))
    rep["scale_drift"] = {
        "segments": 20,
        "max_min_ratio_of_median_variance_by_channel": {ch: float(np.exp(spread[i])) for i, ch in enumerate(chans)},
        "late30_vs_early70_variance_ratio_by_channel": {ch: float(late_vs_early[i]) for i, ch in enumerate(chans)},
    }

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / f"audit_{dev}.json").write_text(json.dumps(rep, indent=1))

    # --- Figure 1: grand average, occipital vs frontal ------------------------
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axhline(0, color=plotstyle.GRID, lw=1)
    for members, kind, color in ((POSTERIOR[dev], "Posterior", plotstyle.SERIES[0]),
                                 (FRONTAL[dev], "Frontal", plotstyle.SERIES[1])):
        if not members:
            continue
        if members == chans:
            kind = "Channel"
        idx = [chans.index(c) for c in members]
        ax.plot(t_ms, grand[idx].mean(axis=0), color=color, label=f"{kind} ({', '.join(members)})")
    ax.set_xlim(0, 1000)
    ax.set_xlabel("Time from trial start (ms)")
    ax.set_ylabel("Mean amplitude (µV)")
    ax.set_title(f"{dev}: average of all {n:,} digit trials, labels not used")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig(out / f"audit_{dev}_grand_average.png")
    plt.close(fig)

    # --- Figure 2: scale along the recording ----------------------------------
    fig, ax = plt.subplots(figsize=(8, 4))
    rel = np.exp(seg_med - np.median(seg_med[:14], axis=0))   # relative to the training period
    if n_ch > 1:
        for i in range(n_ch):
            ax.plot(seg_pos, rel[:, i], color=plotstyle.NEUTRAL, lw=1, alpha=0.6)
        ax.plot([], [], color=plotstyle.NEUTRAL, lw=1, label="Single channels")
    ax.plot(seg_pos, np.exp(np.log(rel).mean(axis=1)), color=plotstyle.SERIES[0],
            label="Mean of channels" if n_ch > 1 else f"Channel {chans[0]}")
    ax.axvline(0.70, color=plotstyle.TEXT_SECONDARY, lw=1, ls="--")
    ax.axvline(0.85, color=plotstyle.TEXT_SECONDARY, lw=1, ls="--")
    top = ax.get_ylim()[1]
    for x, name in ((0.35, "train"), (0.775, "validation"), (0.925, "test")):
        ax.text(x, top, name, ha="center", va="top", color=plotstyle.TEXT_SECONDARY, fontsize=9,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.set_xlabel("Position in the recording (0 = first trial, 1 = last)")
    ax.set_ylabel("Signal variance relative to the training period")
    ax.set_title(f"{dev}: signal scale along the recording")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig(out / f"audit_{dev}_scale.png")
    plt.close(fig)

    print(json.dumps({k: rep[k] for k in ("n_digit_events", "duplicates", "quality")}, indent=1))
    print("grand average:", {c: rep["grand_average"][c] for c in POSTERIOR[dev]})
    print("scale late/early:", {k: round(v, 2) for k, v in rep["scale_drift"]["late30_vs_early70_variance_ratio_by_channel"].items()})


if __name__ == "__main__":
    main()
