"""AF detector v3 building blocks (designed on afdb + ltafdb only).

* RR-pattern features: separate AF (irregularly irregular) from regularly irregular rhythms - bigeminy /
  trigeminy (alternating or periodic RR), atrial flutter with variable conduction (RR clustered on a few
  multiples), sinus rhythm with isolated ectopy - which RR-variability features alone confuse with AF.
* Causal (real-time) context: neighbouring-window medians over past windows only, so a decision at the end of
  window i uses no later signal (two-sided context is the retrospective / Holter mode).
* Causal smoothing and beat-level refinement of AF episode boundaries.
All functions are simple loops / medians so they port directly to C.
"""
from __future__ import annotations

import numpy as np

RR_PATTERN_FEATURES = ["rr_ac1", "rr_ac2", "rr_alt_frac", "rr_gap_ratio", "rr_cluster_frac", "rr_period3"]


def _autocorr(x: np.ndarray, lag: int) -> float:
    if len(x) <= lag + 2:
        return np.nan
    a, b = x[:-lag] - x.mean(), x[lag:] - x.mean()
    den = np.sqrt(np.sum(a * a) * np.sum(b * b))
    return float(np.sum(a * b) / den) if den > 0 else np.nan


def rr_pattern(rr: np.ndarray) -> np.ndarray:
    """Six pattern features of one window's RR series (seconds)."""
    f = np.full(len(RR_PATTERN_FEATURES), np.nan, dtype=np.float32)
    if len(rr) < 6:
        return f
    m = float(np.median(rr))
    d = np.diff(rr)
    f[0] = _autocorr(rr, 1)                                   # bigeminy: strongly negative
    f[1] = _autocorr(rr, 2)                                   # bigeminy: strongly positive
    s = np.sign(d[np.abs(d) > 0.03 * m])
    f[2] = float(np.mean(s[1:] != s[:-1])) if len(s) > 2 else np.nan   # short-long alternation
    srt = np.sort(rr)
    f[3] = float(np.max(np.diff(srt)) / m) if m > 0 else np.nan        # gap between RR clusters
    # fraction of RR within the two most populated 6 % bins (clustered vs continuous spread)
    hist, _ = np.histogram(rr / m, bins=np.arange(0.3, 2.31, 0.06))
    f[4] = float(np.sort(hist)[-2:].sum() / len(rr))
    f[5] = _autocorr(rr, 3)                                   # trigeminy
    return f


def rr_pattern_windows(beats: np.ndarray, starts: np.ndarray, w: int, fs: float) -> np.ndarray:
    beats = np.sort(np.asarray(beats))
    X = np.full((len(starts), len(RR_PATTERN_FEATURES)), np.nan, dtype=np.float32)
    for k, s in enumerate(starts):
        lo, hi = np.searchsorted(beats, [s, s + w])
        if hi - lo >= 7:
            X[k] = rr_pattern(np.diff(beats[lo:hi]) / fs)
    return X


def context_causal(X: np.ndarray, k: int) -> np.ndarray:
    """Median of each feature over the current and the k previous windows (no look-ahead)."""
    out = np.empty_like(X)
    for i in range(len(X)):
        with np.errstate(all="ignore"):
            out[i] = np.nanmedian(X[max(0, i - k):i + 1], axis=0)
    return out


def smooth_causal(p: np.ndarray, k: int) -> np.ndarray:
    """Median of the current and the k previous probabilities."""
    if k <= 0:
        return p
    return np.array([np.median(p[max(0, i - k):i + 1]) for i in range(len(p))])


def hysteresis(p: np.ndarray, on: float, off: float) -> np.ndarray:
    """AF state per window: switches on at p >= on, stays on while p >= off. on == off is a plain threshold.
    Causal (each decision uses only the current and earlier windows)."""
    if off > on:
        raise ValueError(f"off threshold {off} above on threshold {on}")
    y = np.zeros(len(p), dtype=bool)
    state = False
    for i, v in enumerate(p):
        state = v >= (off if state else on)
        y[i] = state
    return y


def irregularity(beats: np.ndarray, fs: float, half: int = 4) -> np.ndarray:
    """Per-beat RR irregularity: mean |successive RR difference| / mean RR over +-half beats."""
    rr = np.diff(np.asarray(beats)) / fs
    n = len(beats)
    out = np.full(n, np.nan)
    if len(rr) < 3:
        return out
    d = np.abs(np.diff(rr))
    for i in range(n):
        a, b = max(0, i - half), min(len(d), i + half)
        if b - a >= 2:
            out[i] = np.mean(d[a:b]) / np.mean(rr[a:min(len(rr), b + 1)])
    return out


def refine_mask(af_mask: np.ndarray, beats: np.ndarray, fs: float, thr: float, reach: int) -> np.ndarray:
    """Move each AF episode boundary (from the window grid) to the nearest beat where the local irregularity
    crosses thr, searching up to `reach` samples on either side. Episodes are never merged or created."""
    m = af_mask.copy()
    beats = np.asarray(beats)
    if len(beats) < 10:
        return m
    irr = irregularity(beats, fs)
    for e in np.flatnonzero(np.diff(af_mask.astype(np.int8))):
        onset = (not af_mask[e]) and af_mask[e + 1]
        lo, hi = np.searchsorted(beats, [e - reach, e + reach])
        if hi - lo < 3:
            continue
        seg_b, seg_i = beats[lo:hi], irr[lo:hi]
        above = np.flatnonzero(np.isfinite(seg_i) & (seg_i >= thr))
        if not len(above):
            continue
        if onset:                       # AF starts at the first irregular beat near the window edge
            new = int(seg_b[above[0]])
            if new > e:
                m[e + 1:new] = False
            else:
                m[new:e + 1] = True
        else:                           # AF ends after the last irregular beat near the window edge
            new = int(seg_b[above[-1]])
            if new < e:
                m[new + 1:e + 1] = False
            else:
                m[e + 1:new + 1] = True
    return m
