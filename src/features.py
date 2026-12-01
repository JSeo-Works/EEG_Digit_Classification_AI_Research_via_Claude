"""Extract features from every trial, without using labels.

Every feature is computed from one trial only (the first 250 samples for EPOC),
so extraction cannot leak information between training, validation and test.

Feature groups of the first small pass ("loop 1"):
    band     standard bands: log power, relative power, differential entropy
    psd5     log PSD in 5 Hz bins up to 45 Hz
    time     time-domain statistics
    hjorth   Hjorth activity, mobility, complexity
    erp      mean amplitude in time windows

Writes data/features/<device>_loop1.npz (not tracked) and
results/features_<device>_loop1.json (names and group sizes).

Usage:
    python src/features.py --device EP
"""

import argparse
import json

import numpy as np
from scipy.signal import butter, sosfiltfilt, welch
from scipy.stats import kurtosis, skew

from dataset import CHANNELS, ROOT, SFREQ, detrend_trials, load_events

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
PSD5_EDGES = list(range(0, 50, 5))                       # 0-5, 5-10, ..., 40-45 Hz
ERP_WINDOWS_MS = [(0, 100), (100, 200), (200, 300), (300, 500),
                  (500, 750), (750, 1000), (1000, 1500), (1500, 2000)]
EPS = 1e-12


def psd(X, sf):
    """Welch PSD at 1 Hz resolution. Returns freqs and (n, channels, freqs)."""
    return welch(X, fs=sf, nperseg=sf, noverlap=int(0.75 * sf), axis=-1)


def group_band(X, sf, chans):
    f, P = psd(X, sf)
    total = P[..., (f >= 1) & (f < 45)].sum(-1)
    feats, names = [], []
    for band, (lo, hi) in BANDS.items():
        sel = (f >= lo) & (f < hi)
        feats.append(np.log(P[..., sel].mean(-1) + EPS))
        names += [f"band_logpow_{band}_{c}" for c in chans]
        feats.append(P[..., sel].sum(-1) / (total + EPS))
        names += [f"band_relpow_{band}_{c}" for c in chans]
        # Differential entropy of the band-passed signal, as in Seo et al. 2020:
        # DE = 0.5 * log(2 * pi * e * variance).
        sos = butter(4, (lo, hi), btype="bandpass", fs=sf, output="sos")
        var = sosfiltfilt(sos, X, axis=-1).var(-1)
        feats.append(0.5 * np.log(2 * np.pi * np.e * var + EPS))
        names += [f"band_de_{band}_{c}" for c in chans]
    return np.concatenate(feats, axis=1), names


def group_psd5(X, sf, chans):
    f, P = psd(X, sf)
    feats, names = [], []
    for lo, hi in zip(PSD5_EDGES[:-1], PSD5_EDGES[1:]):
        # The 0 Hz bin is removed by detrending, so the first bin covers 1-4 Hz.
        sel = (f >= max(lo, 1)) & (f < hi)
        feats.append(np.log(P[..., sel].mean(-1) + EPS))
        names += [f"psd5_{lo}-{hi}hz_{c}" for c in chans]
    return np.concatenate(feats, axis=1), names


def group_time(X, sf, chans):
    d = np.diff(X, axis=-1)
    signs = np.signbit(X)
    feats = [
        np.log(X.var(-1) + EPS),
        skew(X, axis=-1),
        kurtosis(X, axis=-1),
        np.log(np.ptp(X, axis=-1) + EPS),
        (signs[..., 1:] != signs[..., :-1]).mean(-1),
        np.log(np.abs(d).sum(-1) + EPS),
    ]
    labels = ["logvar", "skew", "kurtosis", "logptp", "zerocross", "loglinelen"]
    names = [f"time_{l}_{c}" for l in labels for c in chans]
    return np.concatenate(feats, axis=1), names


def group_hjorth(X, sf, chans):
    d1 = np.diff(X, axis=-1)
    d2 = np.diff(d1, axis=-1)
    v0, v1, v2 = X.var(-1), d1.var(-1), d2.var(-1)
    mobility = np.sqrt(v1 / (v0 + EPS))
    complexity = np.sqrt(v2 / (v1 + EPS)) / (mobility + EPS)
    feats = [np.log(v0 + EPS), mobility, complexity]
    names = [f"hjorth_{l}_{c}" for l in ("activity", "mobility", "complexity") for c in chans]
    return np.concatenate(feats, axis=1), names


def group_erp(X, sf, chans):
    t_ms = np.arange(X.shape[-1]) / sf * 1000
    feats, names = [], []
    for lo, hi in ERP_WINDOWS_MS:
        sel = (t_ms >= lo) & (t_ms < hi)
        feats.append(X[..., sel].mean(-1))
        names += [f"erp_{lo}-{hi}ms_{c}" for c in chans]
    return np.concatenate(feats, axis=1), names


GROUPS = {"band": group_band, "psd5": group_psd5, "time": group_time,
          "hjorth": group_hjorth, "erp": group_erp}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="EP")
    ap.add_argument("--chunk", type=int, default=8000)
    args = ap.parse_args()
    dev, sf, chans = args.device, SFREQ[args.device], CHANNELS[args.device]

    data = load_events(dev, digits_only=True)
    n = len(data["y"])
    blocks, names, groups = [], None, None
    for start in range(0, n, args.chunk):
        X = detrend_trials(data["X"][start:start + args.chunk])
        parts, part_names, part_groups = [], [], []
        for g, fn in GROUPS.items():
            F, nm = fn(X, sf, chans)
            parts.append(F.astype(np.float32))
            part_names += nm
            part_groups += [g] * len(nm)
        blocks.append(np.concatenate(parts, axis=1))
        names, groups = part_names, part_groups
        print(f"  {min(start + args.chunk, n)}/{n}", flush=True)
    F = np.concatenate(blocks)
    assert F.shape == (n, len(names))
    # A completely flat channel has no defined skewness or kurtosis. Such values
    # are set to 0 and counted; the flat signal itself stays visible to the
    # models through the variance features.
    bad = ~np.isfinite(F)
    n_bad, bad_features = int(bad.sum()), sorted({names[j].rsplit("_", 1)[0] for j in np.flatnonzero(bad.any(axis=0))})
    F[bad] = 0.0

    out = ROOT / "data" / "features"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{dev}_loop1.npz", F=F, names=np.array(names), groups=np.array(groups),
             y=data["y"], event=data["event"], order=data["order"])
    summary = {"device": dev, "n_events": int(n), "n_features": len(names),
               "group_sizes": {g: groups.count(g) for g in GROUPS},
               "trial_length_samples": int(data["X"].shape[-1]),
               "undefined_values_set_to_zero": n_bad, "features_with_undefined_values": bad_features,
               "names": names}
    (ROOT / "results" / f"features_{dev}_loop1.json").write_text(json.dumps(summary, indent=1))
    print({k: summary[k] for k in ("n_events", "n_features", "group_sizes",
                                   "undefined_values_set_to_zero", "features_with_undefined_values")})


if __name__ == "__main__":
    main()
