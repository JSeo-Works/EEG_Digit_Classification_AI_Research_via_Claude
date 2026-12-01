"""Phase 2 data: raw EPOC trials for the deep-learning models.

Builds a cache of the development region only (training + validation trials).
The test trials are never written to the cache, so no Phase 2 script can read
them by accident.

Splits (all event-level, as in Phase 1):
  fit   training trials used for gradient updates
  stop  the last 10% of each digit's training trials in recording order, with
        a 100-trial buffer before them; used only to decide when to stop
  val   the Phase 1 validation set; used to compare models and settings

Preprocessing, all label-free:
  - per trial and channel: remove the mean and the linear trend (Phase 1);
  - per channel: divide by the standard deviation over the training trials;
  - clip to +-CLIP standard deviations (artifacts reach 200+ SD; the 99.9th
    percentile of |x| on the fit trials is about 9).

Usage:
    python src/dl_data.py            # build data/cache/EP_dl.npz
"""

import numpy as np

from dataset import CHANNELS, ROOT, SFREQ, detrend_trials, load_events
from split import BUFFER, make_split

DEVICE = "EP"
CACHE = ROOT / "data" / "cache" / f"{DEVICE}_dl.npz"
STOP_FRACTION = 0.10
CLIP = 20.0

# Channel subsets and time windows used in the input variants.
CH = CHANNELS[DEVICE]
OCCIPITOTEMPORAL = ["T7", "P7", "O1", "O2", "P8", "T8"]
FRONTAL = ["AF3", "AF4", "F3", "F4", "F7", "F8", "FC5", "FC6"]
RESPONSE_WINDOW_MS = (250, 1250)


def stop_split(y, order, fraction=STOP_FRACTION, buffer=BUFFER):
    """Split training trials into fit / stop, per digit in recording order."""
    stop = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        idx = idx[np.argsort(order[idx], kind="stable")]
        stop.append(idx[int(round((1 - fraction) * len(idx))):])
    stop = np.sort(np.concatenate(stop))
    fit = np.setdiff1d(np.arange(len(y)), stop)
    fit = fit[order[fit] <= order[stop].min() - buffer]
    assert order[fit].max() + buffer <= order[stop].min()
    return fit, stop


def build():
    data = load_events(DEVICE, digits_only=True)
    sets, _ = make_split(data["y"], data["order"])
    tr, va = sets["train"], sets["val"]                    # test indices are not used
    y, order = data["y"], data["order"]
    fit_local, stop_local = stop_split(y[tr], order[tr])
    fit, stop = tr[fit_local], tr[stop_local]

    X_tr = detrend_trials(data["X"][tr])
    scale = X_tr.std(axis=(0, 2)).astype(np.float32)       # per channel, training trials only
    del X_tr

    def prep(idx):
        return np.clip(detrend_trials(data["X"][idx]) / scale[None, :, None], -CLIP, CLIP)

    out = {"X_fit": prep(fit), "y_fit": y[fit], "order_fit": order[fit],
           "X_stop": prep(stop), "y_stop": y[stop], "order_stop": order[stop],
           "X_val": prep(va), "y_val": y[va], "order_val": order[va],
           "scale": scale, "clip": CLIP, "channels": np.array(CH), "sfreq": SFREQ[DEVICE]}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, **out)
    return out


def load():
    if not CACHE.exists():
        build()
    d = np.load(CACHE)
    return {k: d[k] for k in d.files}


def select(X, channels=None, window_ms=None, sfreq=SFREQ[DEVICE]):
    """Pick a channel subset and/or a time window from (trials, channels, samples)."""
    if channels is not None:
        X = X[:, [CH.index(c) for c in channels]]
    if window_ms is not None:
        a, b = (int(round(t * sfreq / 1000)) for t in window_ms)
        X = X[:, :, a:b]
    return X


def remove_ocular(d):
    """Regress horizontal and vertical eye-movement proxies out of the other channels.

    Proxies: F7 - F8 (horizontal) and the mean of AF3 and AF4 (vertical). One
    least-squares coefficient pair per channel, fitted on the fit trials without
    labels. The four proxy channels are then dropped.
    """
    def proxies(X):
        h = X[:, CH.index("F7")] - X[:, CH.index("F8")]
        v = 0.5 * (X[:, CH.index("AF3")] + X[:, CH.index("AF4")])
        return np.stack([h, v], axis=-1)                  # (trials, samples, 2)

    keep = [c for c in CH if c not in ("F7", "F8", "AF3", "AF4")]
    P = proxies(d["X_fit"]).reshape(-1, 2)
    coefs = {}
    for c in keep:
        target = d["X_fit"][:, CH.index(c)].reshape(-1)
        coefs[c] = np.linalg.lstsq(P, target, rcond=None)[0].astype(np.float32)

    def clean(X):
        Pt = proxies(X)
        return np.stack([X[:, CH.index(c)] - Pt @ coefs[c] for c in keep], axis=1).astype(np.float32)

    out = dict(d)
    for part in ("fit", "stop", "val"):
        out[f"X_{part}"] = clean(d[f"X_{part}"])
    return out, keep, {c: v.tolist() for c, v in coefs.items()}


if __name__ == "__main__":
    d = build()
    for part in ("fit", "stop", "val"):
        X, y = d[f"X_{part}"], d[f"y_{part}"]
        print(f"{part:5s} {X.shape} per digit {np.bincount(y, minlength=10).tolist()} "
              f"order {d[f'order_{part}'].min()}-{d[f'order_{part}'].max()}")
    a = np.abs(d["X_fit"])
    print("fit |x| percentiles 50/99/99.9/max:", np.percentile(a, [50, 99, 99.9]).round(2), a.max().round(1))
