"""RR-interval / HRV features and a P-wave absence proxy for one ECG window."""
from __future__ import annotations

import numpy as np

FEATURE_NAMES = [
    "n_beats", "mean_rr", "median_rr", "sdnn", "rmssd", "rmssd_norm", "pnn20", "pnn50", "cov",
    "mad_drr_norm", "iqr_drr_norm", "sampen", "cosen", "tpr", "sd1", "sd2", "sd1_sd2", "shannon_ent",
    "frac_big_drr", "max_drr_norm", "p_coherence", "p_corr", "qrs_corr", "hr",
]


def sample_entropy(x: np.ndarray, m: int = 2, r: float | None = None) -> float:
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < m + 3:
        return np.nan
    if r is None:
        r = 0.2 * np.std(x)
    if r <= 0:
        return 0.0

    def count(mm):
        t = np.array([x[i:i + mm] for i in range(n - m)])
        d = np.max(np.abs(t[:, None, :] - t[None, :, :]), axis=2)
        return (np.sum(d <= r) - len(t)) / 2

    b, a = count(m), count(m + 1)
    if a == 0 or b == 0:
        return np.log((n - m) * (n - m - 1) / 2)  # upper bound when no matches
    return float(-np.log(a / b))


def turning_point_ratio(x: np.ndarray) -> float:
    if len(x) < 3:
        return np.nan
    tp = np.sum(((x[1:-1] > x[:-2]) & (x[1:-1] > x[2:])) | ((x[1:-1] < x[:-2]) & (x[1:-1] < x[2:])))
    return float(tp / ((2 * len(x) - 4) / 3))


def _templates(sig: np.ndarray, beats: np.ndarray, fs: float, a_s: float, b_s: float):
    a, b = int(a_s * fs), int(b_s * fs)
    segs = [sig[q - a:q + b] for q in beats if q - a >= 0 and q + b <= len(sig)]
    return np.array(segs) if segs else np.empty((0, a + b))


def p_wave_features(sig: np.ndarray, beats: np.ndarray, fs: float) -> tuple[float, float, float]:
    """P-wave absence proxy.

    p_coherence: power of the ensemble-averaged P-region (250-80 ms before R) relative to the mean single-beat
    P-region power. Organised P waves average coherently (high), f-waves / noise do not (low).
    p_corr: mean correlation of each beat's P-region with the average P-region.
    qrs_corr: mean correlation of the QRS region (+-60 ms) with its template (morphology stability / quality).
    """
    P = _templates(sig, beats, fs, 0.25, -0.08)
    Q = _templates(sig, beats, fs, 0.06, 0.06)
    pc = pcor = qc = np.nan
    if len(P) >= 3:
        P = P - P.mean(axis=1, keepdims=True)
        avg = P.mean(axis=0)
        single = np.mean(np.var(P, axis=1)) + 1e-9
        pc = float(np.var(avg) / single)
        cs = [np.corrcoef(p, avg)[0, 1] for p in P if np.std(p) > 0]
        pcor = float(np.nanmean(cs)) if cs else np.nan
    if len(Q) >= 3:
        Q = Q - Q.mean(axis=1, keepdims=True)
        avg = Q.mean(axis=0)
        cs = [np.corrcoef(q, avg)[0, 1] for q in Q if np.std(q) > 0]
        qc = float(np.nanmean(cs)) if cs else np.nan
    return pc, pcor, qc


def rr_features(beats: np.ndarray, fs: float, sig: np.ndarray | None = None) -> np.ndarray:
    """Feature vector for one window. beats: sample indices within the window."""
    f = dict.fromkeys(FEATURE_NAMES, np.nan)
    beats = np.asarray(beats)
    f["n_beats"] = len(beats)
    if len(beats) >= 4:
        rr = np.diff(beats) / fs
        drr = np.diff(rr)
        m = rr.mean()
        f["mean_rr"] = m
        f["median_rr"] = np.median(rr)
        f["hr"] = 60.0 / m
        f["sdnn"] = rr.std()
        f["rmssd"] = np.sqrt(np.mean(drr ** 2))
        f["rmssd_norm"] = f["rmssd"] / m
        f["pnn20"] = np.mean(np.abs(drr) > 0.02)
        f["pnn50"] = np.mean(np.abs(drr) > 0.05)
        f["cov"] = rr.std() / m
        f["mad_drr_norm"] = np.median(np.abs(drr)) / m
        f["iqr_drr_norm"] = (np.percentile(drr, 75) - np.percentile(drr, 25)) / m
        se = sample_entropy(rr, 1, 0.03)  # fixed tolerance 30 ms (COSEn-style) for short series
        f["sampen"] = se
        f["cosen"] = se - np.log(2 * 0.03) - np.log(m) if np.isfinite(se) else np.nan
        f["tpr"] = turning_point_ratio(rr)
        sd1 = np.std(drr) / np.sqrt(2)
        sd2 = np.sqrt(max(0.0, 2 * rr.var() - sd1 ** 2))
        f["sd1"], f["sd2"] = sd1, sd2
        f["sd1_sd2"] = sd1 / sd2 if sd2 > 0 else np.nan
        h, _ = np.histogram(rr / m, bins=16, range=(0.5, 1.5))
        p = h[h > 0] / h.sum()
        f["shannon_ent"] = float(-np.sum(p * np.log2(p)))
        f["frac_big_drr"] = np.mean(np.abs(drr) / m > 0.15)
        f["max_drr_norm"] = np.max(np.abs(drr)) / m
    if sig is not None and len(beats) >= 3:
        f["p_coherence"], f["p_corr"], f["qrs_corr"] = p_wave_features(sig, beats, fs)
    return np.array([f[k] for k in FEATURE_NAMES], dtype=np.float32)


def window_feature_matrix(sig: np.ndarray, beats: np.ndarray, starts: np.ndarray, w: int, fs: float,
                          margin_s: float = 1.0) -> np.ndarray:
    """Features for each window. Beats within [s, s+w) plus their signal context."""
    beats = np.sort(np.asarray(beats))
    X = np.empty((len(starts), len(FEATURE_NAMES)), dtype=np.float32)
    for i, s in enumerate(starts):
        lo, hi = np.searchsorted(beats, [s, s + w])
        X[i] = rr_features(beats[lo:hi], fs, sig)
    return X


def add_context(X: np.ndarray, k: int = 1) -> np.ndarray:
    """Append mean of the features over the +-k neighbouring windows of the same record (contiguous windows).

    AF episodes persist for minutes, so neighbouring-window context is a legitimate within-record signal
    (it uses only the ECG, never labels).
    """
    if k <= 0:
        return X
    n = len(X)
    ctx = np.empty_like(X)
    for i in range(n):
        a, b = max(0, i - k), min(n, i + k + 1)
        with np.errstate(all="ignore"):
            ctx[i] = np.nanmedian(X[a:b], axis=0)
    return np.hstack([X, ctx])
