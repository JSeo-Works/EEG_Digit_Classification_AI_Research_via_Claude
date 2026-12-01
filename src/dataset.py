"""Load processed MindBigData events and apply the per-trial preprocessing.

One sample is one event: a 2-second trial with all channels of the device,
cropped to a fixed length by prepare_data.py (250 samples for EPOC).
"""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

SFREQ = {"EP": 128, "IN": 128, "MU": 220, "MW": 512}
CHANNELS = {
    "EP": ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1",
           "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"],
    "IN": ["AF3", "AF4", "T7", "T8", "PZ"],
    "MU": ["TP9", "FP1", "FP2", "TP10"],
    "MW": ["FP1"],
}


def load_events(device, digits_only=True):
    """Return events in recording order.

    ``order`` is each event's rank in the recording among *all* events of the
    file (the -1 class included), so distances in ``order`` are distances in
    recording time even after the -1 events are dropped.
    """
    d = np.load(PROCESSED / f"{device}.npz")
    by_time = np.argsort(d["file_pos"], kind="stable")
    y = d["y"][by_time].astype(np.int64)
    order = np.arange(len(y))
    keep = y >= 0 if digits_only else np.ones(len(y), bool)
    return {
        "X": d["X"][by_time][keep],
        "y": y[keep],
        "event": d["event"][by_time][keep],
        "order": order[keep],
    }


def detrend_trials(X):
    """Remove the mean and the linear trend of every channel of every trial.

    Label-free and per trial, so it cannot leak information between sets. No
    further filtering: the EPOC already outputs 0.16-43 Hz, and filtering a
    2-second segment again would distort both ends.
    """
    X = X.astype(np.float32, copy=True)
    t = np.arange(X.shape[-1], dtype=np.float32)
    t -= t.mean()
    X -= X.mean(axis=-1, keepdims=True)
    slope = (X * t).sum(axis=-1, keepdims=True) / (t * t).sum()
    X -= slope * t
    return X
