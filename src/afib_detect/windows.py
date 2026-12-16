"""Fixed-length windowing and labelling.

A window is labelled AF (1) if >= af_threshold of its samples are AFIB. It is labelled non-AF (0) only if it
contains no AFIB at all. Windows with 0 < AF fraction < af_threshold (transitions) are ambiguous and dropped from
training/evaluation, as are windows containing any atrial flutter (AFL) or unannotated samples.
"""
from __future__ import annotations

import numpy as np

from .data import AF, AFL, UNKNOWN


def window_starts(n: int, fs: float, win_s: float, step_s: float | None = None) -> np.ndarray:
    w = int(win_s * fs)
    s = int((step_s or win_s) * fs)
    return np.arange(0, max(0, n - w + 1), s)


def window_labels(labels: np.ndarray, starts: np.ndarray, w: int, af_threshold: float = 0.5):
    """Return (y, keep, af_frac): y in {0,1}; keep marks unambiguous windows."""
    y = np.zeros(len(starts), dtype=np.int8)
    keep = np.zeros(len(starts), dtype=bool)
    frac = np.zeros(len(starts), dtype=np.float32)
    for i, s in enumerate(starts):
        seg = labels[s:s + w]
        af = float(np.mean(seg == AF))
        frac[i] = af
        if np.any(seg == AFL) or np.any(seg == UNKNOWN):
            continue
        if af >= af_threshold:
            y[i], keep[i] = 1, True
        elif af == 0.0:
            y[i], keep[i] = 0, True
    return y, keep, frac
