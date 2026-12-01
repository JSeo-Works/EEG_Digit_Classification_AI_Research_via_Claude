"""Extract the whole feature pool for one device.

Label-free groups are computed from one trial at a time. Two kinds of groups
need the training set and are fitted on it only:
    fitted      tangent-space features (reference covariance from training trials)
    supervised  xDAWN covariances and filter-bank CSP (use training labels)
The ``artifact`` group is a control and is kept out of the modelling pool.

Writes data/features/<device>_pool.npz (not tracked) and
results/pool_<device>.json (group sizes and notes).

Usage:
    python src/pool.py --device EP
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import time
from multiprocessing import get_context

import numpy as np
import pywt
import scipy.special
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter, hilbert, sosfiltfilt, welch
from scipy.stats import kurtosis, skew

from dataset import CHANNELS, ROOT, SFREQ, detrend_trials, load_events
from split import make_split

EPS = 1e-12
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
ERP_WINDOWS_MS = [(0, 100), (100, 200), (200, 300), (300, 500),
                  (500, 750), (750, 1000), (1000, 1500), (1500, 2000)]
PAIRS = {
    "EP": [("AF3", "AF4"), ("F7", "F8"), ("F3", "F4"), ("FC5", "FC6"), ("T7", "T8"), ("P7", "P8"), ("O1", "O2")],
    "IN": [("AF3", "AF4"), ("T7", "T8")],
    "MU": [("TP9", "TP10"), ("FP1", "FP2")],
    "MW": [],
}
REGIONS = {
    "EP": {"frontal": ["AF3", "AF4", "F3", "F4", "F7", "F8", "FC5", "FC6"], "temporal": ["T7", "T8"],
           "parietal": ["P7", "P8"], "occipital": ["O1", "O2"]},
    "IN": {"frontal": ["AF3", "AF4"], "temporal": ["T7", "T8"], "parietal": ["PZ"]},
    "MU": {"frontal": ["FP1", "FP2"], "temporal": ["TP9", "TP10"]},
    "MW": {"frontal": ["FP1"]},
}
# Features that a 2-second trial cannot estimate reliably; kept, but flagged.
LOW_RELIABILITY = ("nonlin_dfa", "nonlin_hurst", "pac_")

_G = {}   # globals shared with worker processes (set before the pool forks; needs the fork start method)


# ----------------------------------------------------------------------------
# Shared intermediates
# ----------------------------------------------------------------------------
def context(X, dev):
    sf, chans = SFREQ[dev], CHANNELS[dev]
    f, P = welch(X, fs=sf, nperseg=sf, noverlap=int(0.75 * sf), axis=-1)
    Xb, env, ph = {}, {}, {}
    for band, (lo, hi) in BANDS.items():
        sos = butter(4, (lo, hi), btype="bandpass", fs=sf, output="sos")
        xb = sosfiltfilt(sos, X, axis=-1).astype(np.float32)
        an = hilbert(xb, axis=-1)
        Xb[band], env[band], ph[band] = xb, np.abs(an).astype(np.float32), np.angle(an).astype(np.float32)
    return {"X": X, "sf": sf, "chans": chans, "dev": dev, "f": f, "P": P, "Xb": Xb, "env": env, "ph": ph,
            "t_ms": np.arange(X.shape[-1]) / sf * 1000}


def psd_bins(P, f, edges):
    """Log mean PSD per bin -> (n, bins, channels). The 0 Hz bin is excluded."""
    out = [np.log(P[..., (f >= max(lo, 1)) & (f < hi)].mean(-1) + EPS) for lo, hi in zip(edges[:-1], edges[1:])]
    return np.stack(out, axis=1)


def flat(A, labels, chans, prefix):
    """(n, k, channels) -> (n, k * channels) with names prefix_label_channel."""
    return A.reshape(len(A), -1), [f"{prefix}_{l}_{c}" for l in labels for c in chans]


# ----------------------------------------------------------------------------
# Label-free feature groups: fn(ctx) -> (features, names)
# ----------------------------------------------------------------------------
def g_band(c):
    f, P = c["f"], c["P"]
    total = P[..., (f >= 1) & (f < 45)].sum(-1)
    lp, rp, de = [], [], []
    for band, (lo, hi) in BANDS.items():
        sel = (f >= lo) & (f < hi)
        lp.append(np.log(P[..., sel].mean(-1) + EPS))
        rp.append(P[..., sel].sum(-1) / (total + EPS))
        de.append(0.5 * np.log(2 * np.pi * np.e * c["Xb"][band].var(-1) + EPS))
    c["de"] = np.stack(de, axis=1)
    A = np.concatenate([np.stack(lp, 1), np.stack(rp, 1), c["de"]], axis=1)
    labels = [f"{k}_{b}" for k in ("logpow", "relpow", "de") for b in BANDS]
    return flat(A, labels, c["chans"], "band")


def g_specshape(c):
    f, P = c["f"], c["P"]
    sel = (f >= 1) & (f < 45)
    fs, p = f[sel], P[..., sel]
    q = p / (p.sum(-1, keepdims=True) + EPS)
    entropy = -(q * np.log(q + EPS)).sum(-1) / np.log(len(fs))
    sef95 = fs[np.minimum((np.cumsum(q, -1) < 0.95).sum(-1), len(fs) - 1)]
    a = (f >= 7) & (f <= 13)
    alpha_peak = f[a][P[..., a].argmax(-1)]
    centroid = (q * fs).sum(-1)
    spread = np.sqrt((q * (fs - centroid[..., None]) ** 2).sum(-1))
    flatness = np.exp(np.log(p + EPS).mean(-1)) / (p.mean(-1) + EPS)
    A = np.stack([entropy, sef95, alpha_peak, centroid, spread, flatness], axis=1)
    return flat(A, ["entropy", "sef95", "alphapeak", "centroid", "spread", "flatness"], c["chans"], "specshape")


def g_psd5(c):
    edges = list(range(0, 50, 5))
    c["lp5"] = psd_bins(c["P"], c["f"], edges)
    return flat(c["lp5"], [f"{lo}-{hi}hz" for lo, hi in zip(edges[:-1], edges[1:])], c["chans"], "psd5")


def g_psd2(c):
    edges = list(range(0, 46, 2))
    c["lp2"] = psd_bins(c["P"], c["f"], edges)
    return flat(c["lp2"], [f"{lo}-{hi}hz" for lo, hi in zip(edges[:-1], edges[1:])], c["chans"], "psd2")


def g_noise(c):
    f, P = c["f"], c["P"]
    A = np.log(P[..., (f >= 45) & (f <= 100)].mean(-1) + EPS)[:, None]
    return flat(A, ["over45hz"], c["chans"], "noise")


def g_asym(c):
    """Left-right asymmetry: DASM (difference) and RASM (ratio), as in Seo et al. 2020."""
    pairs, chans = PAIRS[c["dev"]], c["chans"]
    if not pairs:
        return np.zeros((len(c["X"]), 0), np.float32), []
    L = [chans.index(a) for a, _ in pairs]
    R = [chans.index(b) for _, b in pairs]
    pnames = [f"{a}-{b}" for a, b in pairs]
    feats, names = [], []
    sources = (("band", c["de"], list(BANDS)),
               ("psd5", c["lp5"], [f"{lo}-{lo + 5}hz" for lo in range(0, 45, 5)]),
               ("psd2", c["lp2"], [f"{lo}-{lo + 2}hz" for lo in range(0, 44, 2)]))
    for src, A, labels in sources:
        left, right = A[..., L], A[..., R]
        d = left - right
        with np.errstate(divide="ignore", invalid="ignore"):
            r = left / right
        for kind, V in (("dasm", d), ("rasm", r)):
            feats.append(V.reshape(len(V), -1))
            names += [f"asym_{src}_{kind}_{l}_{p}" for l in labels for p in pnames]
    return np.concatenate(feats, axis=1), names


def g_time(c):
    X = c["X"]
    d = np.diff(X, axis=-1)
    s = np.signbit(X)
    A = np.stack([np.log(X.var(-1) + EPS), skew(X, axis=-1), kurtosis(X, axis=-1),
                  np.log(np.ptp(X, axis=-1) + EPS), (s[..., 1:] != s[..., :-1]).mean(-1),
                  np.log(np.abs(d).sum(-1) + EPS)], axis=1)
    return flat(A, ["logvar", "skew", "kurtosis", "logptp", "zerocross", "loglinelen"], c["chans"], "time")


def g_hjorth(c):
    X = c["X"]
    d1 = np.diff(X, axis=-1)
    d2 = np.diff(d1, axis=-1)
    v0, v1, v2 = X.var(-1), d1.var(-1), d2.var(-1)
    mob = np.sqrt(v1 / (v0 + EPS))
    A = np.stack([np.log(v0 + EPS), mob, np.sqrt(v2 / (v1 + EPS)) / (mob + EPS)], axis=1)
    return flat(A, ["activity", "mobility", "complexity"], c["chans"], "hjorth")


def _slope(x, Y):
    """Least-squares slope of each row of Y against x."""
    xc = x - x.mean()
    return ((Y - Y.mean(1, keepdims=True)) * xc).sum(1) / (xc ** 2).sum()


def _perm_entropy(x):
    a, b, cc = x[:, :-2], x[:, 1:-1], x[:, 2:]
    code = (a < b) * 4 + (b < cc) * 2 + (a < cc)
    counts = np.stack([(code == k).sum(1) for k in range(8)], axis=1).astype(np.float64)
    p = counts / counts.sum(1, keepdims=True)
    return -(p * np.log(p + EPS)).sum(1) / np.log(6)


def _higuchi(x, kmax=8):
    S, N = x.shape
    L = np.zeros((S, kmax))
    for k in range(1, kmax + 1):
        acc = np.zeros(S)
        for m in range(k):
            idx = np.arange(m, N, k)
            acc += np.abs(np.diff(x[:, idx], axis=1)).sum(1) * (N - 1) / ((len(idx) - 1) * k) / k
        L[:, k - 1] = acc / k
    return _slope(np.log(1 / np.arange(1, kmax + 1)), np.log(L + EPS))


def _petrosian(x):
    N = x.shape[1]
    d = np.diff(x, axis=1)
    n_delta = (np.signbit(d[:, 1:]) != np.signbit(d[:, :-1])).sum(1)
    return np.log10(N) / (np.log10(N) + np.log10(N / (N + 0.4 * n_delta)))


def _katz(x):
    n = x.shape[1] - 1
    L = np.abs(np.diff(x, axis=1)).sum(1)
    d = np.abs(x - x[:, :1]).max(1)
    return np.log10(n) / (np.log10(n) + np.log10(d / (L + EPS) + EPS))


def _sample_entropy(x, m=2, r_factor=0.2, batch=256):
    S, N = x.shape
    n = N - m
    out = np.zeros(S)
    batch = max(8, int(batch * (250 / N) ** 2))      # keep the pairwise arrays the same size for longer trials
    for s in range(0, S, batch):
        xb = x[s:s + batch]
        r = r_factor * xb.std(1)[:, None, None]
        dm = np.maximum(np.abs(xb[:, :n, None] - xb[:, None, :n]),
                        np.abs(xb[:, 1:n + 1, None] - xb[:, None, 1:n + 1]))
        B = (dm <= r).sum((1, 2)) - n
        d2 = np.abs(xb[:, 2:n + 2, None] - xb[:, None, 2:n + 2])
        A = (np.maximum(dm, d2) <= r).sum((1, 2)) - n
        out[s:s + batch] = np.log((B + 1.0) / (A + 1.0))
    return out


def _hurst(x):
    N = x.shape[1]
    scales = [w for w in (8, 16, 32, 64, 125) if N // w >= 2]
    rs = []
    for w in scales:
        seg = x[:, : (N // w) * w].reshape(len(x), N // w, w)
        dev = np.cumsum(seg - seg.mean(2, keepdims=True), axis=2)
        rs.append(((dev.max(2) - dev.min(2)) / (seg.std(2) + EPS)).mean(1))
    return _slope(np.log(np.array(scales, float)), np.log(np.stack(rs, 1) + EPS))


def _dfa(x):
    N = x.shape[1]
    y = np.cumsum(x - x.mean(1, keepdims=True), axis=1)
    scales = [s for s in (4, 8, 16, 32, 62) if N // s >= 2]
    F = []
    for s in scales:
        seg = y[:, : (N // s) * s].reshape(len(y), N // s, s)
        t = np.arange(s) - (s - 1) / 2
        seg = seg - seg.mean(2, keepdims=True)
        seg = seg - (seg * t).sum(2, keepdims=True) / (t ** 2).sum() * t
        F.append(np.sqrt((seg ** 2).mean((1, 2))))
    return _slope(np.log(np.array(scales, float)), np.log(np.stack(F, 1) + EPS))


def _lzc(x):
    bits = (x > np.median(x, axis=1, keepdims=True)).astype(np.uint8)
    n = x.shape[1]
    out = np.empty(len(x))
    for i, row in enumerate(bits):
        s, pos, count = row.tobytes(), 0, 0
        while pos < n:
            length = 1
            while pos + length <= n and s[pos:pos + length] in s[: pos + length - 1]:
                length += 1
            count += 1
            pos += length
        out[i] = count * np.log2(n) / n
    return out


def g_nonlin(c):
    X = c["X"]
    B, C, T = X.shape
    x = X.reshape(B * C, T).astype(np.float64)
    fns = (("permentropy", _perm_entropy), ("higuchi", _higuchi), ("petrosian", _petrosian), ("katz", _katz),
           ("sampen", _sample_entropy), ("hurst", _hurst), ("dfa", _dfa), ("lzc", _lzc))
    A = np.stack([fn(x).reshape(B, C) for _, fn in fns], axis=1)
    return flat(A, [k for k, _ in fns], c["chans"], "nonlin")


def g_erp(c):
    X, t = c["X"], c["t_ms"]
    A = np.stack([X[..., (t >= lo) & (t < hi)].mean(-1) for lo, hi in ERP_WINDOWS_MS], axis=1)
    return flat(A, [f"{lo}-{hi}ms" for lo, hi in ERP_WINDOWS_MS], c["chans"], "erp")


def g_erpfine(c):
    X, sf = c["X"], c["sf"]
    size = int(round(sf * 0.0625))
    n_bins = X.shape[-1] // size
    A = X[..., : n_bins * size].reshape(*X.shape[:2], n_bins, size).mean(-1).transpose(0, 2, 1)
    labels = [f"{int(round(i * size / sf * 1000))}ms" for i in range(n_bins)]
    return flat(A, labels, c["chans"], "erpfine")


def g_dwt(c):
    coeffs = pywt.wavedec(c["X"], "db4", level=5, axis=-1)          # [A5, D5, D4, D3, D2, D1]
    energy = np.stack([(k ** 2).sum(-1) for k in coeffs], axis=1)    # (n, 6, channels)
    rel = energy / (energy.sum(1, keepdims=True) + EPS)
    ent = []
    for k in coeffs:
        q = k ** 2 / ((k ** 2).sum(-1, keepdims=True) + EPS)
        ent.append(-(q * np.log(q + EPS)).sum(-1))
    A = np.concatenate([np.log(energy + EPS), rel, np.stack(ent, 1)], axis=1)
    sub = ["a5", "d5", "d4", "d3", "d2", "d1"]
    return flat(A, [f"{k}_{s}" for k in ("logenergy", "relenergy", "entropy") for s in sub], c["chans"], "dwt")


def g_corr(c):
    X, chans = c["X"], c["chans"]
    if len(chans) < 2:
        return np.zeros((len(X), 0), np.float32), []
    Z = X / (X.std(-1, keepdims=True) + EPS)
    R = Z @ Z.transpose(0, 2, 1) / X.shape[-1]
    iu = np.triu_indices(len(chans), 1)
    return R[:, iu[0], iu[1]], [f"corr_{chans[i]}-{chans[j]}" for i, j in zip(*iu)]


def g_artifact(c):
    """Control group: slow power and extreme amplitude. Not used for modelling."""
    f, P, X = c["f"], c["P"], c["X"]
    A = np.stack([np.log(P[..., f == 1][..., 0] + EPS), np.log(np.abs(X).max(-1) + EPS)], axis=1)
    return flat(A, ["logpow1hz", "logmaxabs"], c["chans"], "artifact")


def g_subwin(c):
    X, chans = c["X"], c["chans"]
    q = np.percentile(X, [10, 25, 50, 75, 90], axis=-1).transpose(1, 0, 2)
    d = np.diff(X, axis=-1)
    dstat = np.stack([np.abs(d).mean(-1), d.std(-1)], axis=1)
    quarters = np.array_split(np.arange(X.shape[-1]), 4)
    bstd = np.stack([np.stack([np.log(c["Xb"][b][..., qi].var(-1) + EPS) for qi in quarters], 0).std(0)
                     for b in BANDS], axis=1)
    A = np.concatenate([q, dstat, bstd], axis=1)
    labels = [f"q{p}" for p in (10, 25, 50, 75, 90)] + ["diffabsmean", "diffstd"] + [f"powstd_{b}" for b in BANDS]
    F, names = flat(A, labels, chans, "subwin")
    cov = X @ X.transpose(0, 2, 1) / X.shape[-1]
    eig = np.log(np.linalg.eigvalsh(cov.astype(np.float64)).clip(EPS))
    return (np.concatenate([F, eig], axis=1),
            names + [f"subwin_coveig_{i}" for i in range(len(chans))])


def g_conn(c):
    """Magnitude-squared coherence and phase-locking value per band and channel pair."""
    X, chans, sf = c["X"], c["chans"], c["sf"]
    if len(chans) < 2:
        return np.zeros((len(X), 0), np.float32), []
    iu = np.triu_indices(len(chans), 1)
    pnames = [f"{chans[i]}-{chans[j]}" for i, j in zip(*iu)]
    nper = sf // 2
    seg = sliding_window_view(X, nper, axis=-1)[..., :: nper // 4, :]
    seg = (seg - seg.mean(-1, keepdims=True)) * np.hanning(nper).astype(np.float32)
    S = np.fft.rfft(seg, axis=-1).astype(np.complex64)               # (n, ch, segments, freqs)
    fr = np.fft.rfftfreq(nper, 1 / sf)
    Sxy = np.einsum("bisf,bjsf->bijf", S, S.conj()) / S.shape[2]
    pxx = np.real(np.einsum("biif->bif", Sxy))
    coh = np.abs(Sxy[:, iu[0], iu[1]]) ** 2 / (pxx[:, iu[0]] * pxx[:, iu[1]] + EPS)
    feats, names = [], []
    for band, (lo, hi) in BANDS.items():
        feats.append(coh[..., (fr >= lo) & (fr < hi)].mean(-1))
        names += [f"conn_coh_{band}_{p}" for p in pnames]
    for band in BANDS:
        z = np.exp(1j * c["ph"][band]).astype(np.complex64)
        plv = np.abs(np.einsum("bit,bjt->bij", z, z.conj())) / z.shape[-1]
        feats.append(plv[:, iu[0], iu[1]])
        names += [f"conn_plv_{band}_{p}" for p in pnames]
    return np.concatenate(feats, axis=1), names


def g_ar(c, order=6):
    X = c["X"]
    B, C, T = X.shape
    x = X.reshape(B * C, T).astype(np.float64)
    r = np.stack([(x[:, : T - k] * x[:, k:]).sum(1) for k in range(order + 1)], axis=1) / T
    idx = np.abs(np.subtract.outer(np.arange(order), np.arange(order)))
    R = r[:, idx] + np.eye(order) * (1e-6 * r[:, :1, None] + EPS)
    a = np.linalg.solve(R, r[:, 1:, None])[..., 0]
    A = a.reshape(B, C, order).transpose(0, 2, 1)
    return flat(A, [f"a{k + 1}" for k in range(order)], c["chans"], "ar")


def g_pac(c):
    amp = c["env"]["gamma"]
    A = np.stack([np.abs((amp * np.exp(1j * c["ph"][b])).mean(-1)) / (amp.mean(-1) + EPS)
                  for b in ("theta", "alpha")], axis=1)
    return flat(A, ["theta-gamma", "alpha-gamma"], c["chans"], "pac")


def g_ersp(c):
    quarters = np.array_split(np.arange(c["X"].shape[-1]), 4)
    A = np.stack([np.log((c["env"][b][..., qi] ** 2).mean(-1) + EPS) for b in BANDS for qi in quarters], axis=1)
    return flat(A, [f"{b}_q{i + 1}" for b in BANDS for i in range(4)], c["chans"], "ersp")


def g_env(c):
    A = np.stack([fn(c["env"][b]) for b in BANDS for fn in (lambda e: e.mean(-1), lambda e: e.std(-1))], axis=1)
    return flat(A, [f"{b}_{k}" for b in BANDS for k in ("mean", "std")], c["chans"], "env")


def g_region(c):
    chans, dev = c["chans"], c["dev"]
    feats, names = [], []
    for region, members in REGIONS[dev].items():
        idx = [chans.index(m) for m in members]
        for b in BANDS:
            feats.append(np.log(c["Xb"][b][:, idx].mean(1).var(-1) + EPS))
            names.append(f"region_logpow_{b}_{region}")
    for a, bch in PAIRS[dev]:
        i, j = chans.index(a), chans.index(bch)
        for b in BANDS:
            feats.append(np.log((c["Xb"][b][:, i] - c["Xb"][b][:, j]).var(-1) + EPS))
            names.append(f"region_bipolar_{b}_{a}-{bch}")
    return np.stack(feats, axis=1), names


def g_aperiodic(c):
    """Slope and offset of the log-log spectrum (2-40 Hz, alpha range left out)."""
    f, P = c["f"], c["P"]
    sel = (f >= 2) & (f <= 40) & ~((f >= 7) & (f <= 14))
    lx, ly = np.log10(f[sel]), np.log10(P[..., sel] + EPS)
    xc = lx - lx.mean()
    slope = (ly * xc).sum(-1) / (xc ** 2).sum()
    offset = ly.mean(-1) - slope * lx.mean()
    return flat(np.stack([-slope, offset], axis=1), ["exponent", "offset"], c["chans"], "aperiodic")


def g_gfp(c):
    X = c["X"]
    if X.shape[1] < 2:
        return np.zeros((len(X), 0), np.float32), []
    g = X.std(1)
    return np.stack([g.mean(-1), g.std(-1), g.max(-1)], axis=1), ["gfp_mean", "gfp_std", "gfp_max"]


def g_wst(c):
    """Wavelet scattering transform (orders 0-2), averaged over time."""
    X = c["X"]
    B, C, T = X.shape
    if "wst" not in _G:
        if not hasattr(scipy.special, "sph_harm"):      # only kymatio's unused 3D module needs it
            scipy.special.sph_harm = scipy.special.sph_harm_y
        from kymatio.numpy import Scattering1D
        _G["wst"] = Scattering1D(J=4, shape=T, Q=1)
    S = _G["wst"](X.reshape(B * C, T).astype(np.float32)).mean(-1)          # (signals, paths)
    order = _G["wst"].meta()["order"]
    S = np.where(order > 0, np.log(np.abs(S) + EPS), S)
    A = S.reshape(B, C, -1).transpose(0, 2, 1)
    return flat(A, [f"o{o}_{i}" for i, o in enumerate(order)], c["chans"], "wst")


def g_ewt(c, n_modes=5):
    """Empirical wavelet transform: log energy of each adaptive mode."""
    import ewtpy
    X = c["X"]
    B, C, T = X.shape
    x = X.reshape(B * C, T).astype(np.float64)
    out = np.zeros((B * C, n_modes))
    for i, row in enumerate(x):
        try:
            modes, _, _ = ewtpy.EWT1D(row, N=n_modes)
            e = (modes ** 2).sum(0)
            out[i, : len(e)] = np.log(e + EPS)
        except Exception:
            out[i] = np.log(EPS)
    A = out.reshape(B, C, n_modes).transpose(0, 2, 1)
    return flat(A, [f"logenergy_m{k + 1}" for k in range(n_modes)], c["chans"], "ewt")


GROUPS = {
    "band": g_band, "specshape": g_specshape, "psd5": g_psd5, "psd2": g_psd2, "noise": g_noise,
    "asym": g_asym, "time": g_time, "hjorth": g_hjorth, "nonlin": g_nonlin, "erp": g_erp,
    "erpfine": g_erpfine, "dwt": g_dwt, "corr": g_corr, "subwin": g_subwin, "conn": g_conn,
    "ar": g_ar, "pac": g_pac, "ersp": g_ersp, "env": g_env, "region": g_region,
    "aperiodic": g_aperiodic, "gfp": g_gfp, "wst": g_wst, "ewt": g_ewt, "artifact": g_artifact,
}


def extract(X, dev, only=None):
    """All label-free groups for a block of raw trials."""
    c = context(detrend_trials(X), dev)
    feats, names, groups = [], [], []
    for g, fn in GROUPS.items():
        if only and g not in only:
            continue
        F, nm = fn(c)
        assert F.shape == (len(X), len(nm)), (g, F.shape, len(nm))
        feats.append(np.asarray(F, np.float32)); names += nm; groups += [g] * len(nm)
    covs = {"broad": (c["X"] @ c["X"].transpose(0, 2, 1) / X.shape[-1]).astype(np.float32)}
    for b in BANDS:
        covs[b] = (c["Xb"][b] @ c["Xb"][b].transpose(0, 2, 1) / X.shape[-1]).astype(np.float32)
    return np.concatenate(feats, axis=1), names, groups, covs


def _work(span):
    a, b = span
    F, _, _, covs = extract(_G["X"][a:b], _G["dev"])
    return a, F, covs


# ----------------------------------------------------------------------------
# Groups fitted on the training set
# ----------------------------------------------------------------------------
def regularize(cov):
    cov = cov.astype(np.float64)
    tr = np.trace(cov, axis1=1, axis2=2) / cov.shape[1]
    return cov + (1e-6 * tr + EPS)[:, None, None] * np.eye(cov.shape[1])


def fitted_groups(X, y, covs, train, dev):
    """Tangent space (label-free reference) and supervised spatial filters."""
    from pyriemann.estimation import XdawnCovariances
    from pyriemann.spatialfilters import CSP
    from pyriemann.tangentspace import TangentSpace

    chans = CHANNELS[dev]
    feats, names, groups, notes = [], [], [], []
    if len(chans) < 2:
        return feats, names, groups, ["single channel: tangent space, CSP and xDAWN skipped"]
    iu = np.triu_indices(len(chans))
    pair = [f"{chans[i]}-{chans[j]}" for i, j in zip(*iu)]

    for key in ["broad"] + list(BANDS):
        C = regularize(covs[key])
        F = TangentSpace(metric="riemann").fit(C[train]).transform(C)
        g = "ts" if key == "broad" else "fbts"
        feats.append(F.astype(np.float32)); names += [f"{g}_{key}_{p}" for p in pair]; groups += [g] * F.shape[1]

    # Supervised: filters are fitted with training labels only.
    for b in BANDS:
        C = regularize(covs[b])
        n_f = min(4, len(chans))
        F = CSP(nfilter=n_f, log=True).fit(C[train], y[train]).transform(C)
        feats.append(F.astype(np.float32)); names += [f"csp_{b}_{k}" for k in range(n_f)]; groups += ["csp"] * n_f
    try:
        Xd = detrend_trials(X)
        xd = XdawnCovariances(nfilter=1, estimator="oas").fit(Xd[train].astype(np.float64), y[train])
        parts = [xd.transform(Xd[s:s + 4000].astype(np.float64)) for s in range(0, len(Xd), 4000)]
        C = regularize(np.concatenate(parts))
        F = TangentSpace(metric="riemann").fit(C[train]).transform(C)
        feats.append(F.astype(np.float32)); names += [f"xdawn_{k}" for k in range(F.shape[1])]
        groups += ["xdawn"] * F.shape[1]
    except Exception as e:                                  # keep the rest of the pool usable
        notes.append(f"xDAWN skipped: {e!r}"[:200])
    return feats, names, groups, notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="EP")
    ap.add_argument("--chunk", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N events (for testing)")
    args = ap.parse_args()
    dev = args.device
    t0 = time.time()

    data = load_events(dev, digits_only=True)
    X, y, order = data["X"], data["y"], data["order"]
    if args.limit:
        X, y, order = X[: args.limit], y[: args.limit], order[: args.limit]
    n = len(y)
    _, names, groups, _ = extract(X[:8], dev)

    _G["X"], _G["dev"] = X, dev
    spans = [(a, min(a + args.chunk, n)) for a in range(0, n, args.chunk)]
    F = np.zeros((n, len(names)), np.float32)
    covs = None
    with get_context("fork").Pool(args.workers) as pool:
        for k, (a, Fa, ca) in enumerate(pool.imap_unordered(_work, spans)):
            F[a:a + len(Fa)] = Fa
            if covs is None:
                covs = {key: np.zeros((n,) + v.shape[1:], np.float32) for key, v in ca.items()}
            for key, v in ca.items():
                covs[key][a:a + len(v)] = v
            print(f"  chunk {k + 1}/{len(spans)} ({time.time() - t0:.0f}s)", flush=True)

    sets, _ = make_split(y, order) if not args.limit else ({"train": np.arange(int(0.7 * n))}, None)
    f_feats, f_names, f_groups, notes = fitted_groups(X, y, covs, sets["train"], dev)
    if f_feats:
        F = np.concatenate([F] + f_feats, axis=1)
        names, groups = names + f_names, groups + f_groups

    bad = ~np.isfinite(F)
    n_bad = int(bad.sum())
    bad_groups = sorted({groups[j] for j in np.flatnonzero(bad.any(axis=0))})
    F[bad] = 0.0

    out = ROOT / "data" / "features"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{dev}_pool" + (f"_first{args.limit}" if args.limit else "")
    np.savez(out / f"{tag}.npz", F=F, names=np.array(names), groups=np.array(groups),
             y=y, event=data["event"][:n], order=order)
    sizes = {g: groups.count(g) for g in dict.fromkeys(groups)}
    summary = {
        "device": dev, "n_events": int(n), "n_features": len(names), "group_sizes": sizes,
        "control_groups": ["artifact"], "train_fitted_groups": ["ts", "fbts"],
        "train_label_fitted_groups": ["csp", "xdawn"],
        "low_reliability_prefixes": list(LOW_RELIABILITY),
        "undefined_values_set_to_zero": n_bad, "groups_with_undefined_values": bad_groups,
        "notes": notes, "seconds": round(time.time() - t0),
    }
    if not args.limit:
        (ROOT / "results" / f"pool_{dev}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
