"""QRS detection with wfdb's XQRS, with caching."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt
from wfdb import processing

logging.getLogger("wfdb").setLevel(logging.ERROR)


def bandpass(x: np.ndarray, fs: float, lo: float = 0.5, hi: float = 40.0) -> np.ndarray:
    hi = min(hi, 0.45 * fs)
    sos = butter(2, [lo, hi], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, x).astype(np.float32)


def xqrs_detect(x: np.ndarray, fs: float, chunk_s: float = 1800.0) -> np.ndarray:
    """Run XQRS in chunks (long records) and refine peaks to the local max of |signal|."""
    out = []
    n = len(x)
    step = int(chunk_s * fs)
    pad = int(5 * fs)
    for start in range(0, n, step):
        a, b = max(0, start - pad), min(n, start + step + pad)
        seg = x[a:b]
        if len(seg) < 3 * fs:
            continue
        try:
            xq = processing.XQRS(sig=seg.astype(np.float64), fs=fs)
            xq.detect(verbose=False)
            q = np.asarray(xq.qrs_inds, dtype=int) + a
        except Exception:
            q = np.array([], dtype=int)
        q = q[(q >= start) & (q < min(n, start + step))]
        out.append(q)
    q = np.unique(np.concatenate(out)) if out else np.array([], dtype=int)
    if len(q):
        w = int(0.05 * fs)
        f = np.abs(bandpass(x, fs, 5, 30))
        q = np.array([max(0, i - w) + int(np.argmax(f[max(0, i - w):i + w + 1])) for i in q])
        q = np.unique(q)
        # enforce 200 ms refractory
        keep = [q[0]]
        for i in q[1:]:
            if i - keep[-1] >= int(0.2 * fs):
                keep.append(i)
        q = np.array(keep)
    return q


def cached_xqrs(key: str, x: np.ndarray, fs: float, root: Path) -> np.ndarray:
    p = root / "cache" / f"xqrs_fs{int(fs)}" / f"{key}.npy"
    if p.exists():
        return np.load(p)
    q = xqrs_detect(x, fs)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, q)
    return q
