"""NSTDB noise loading and SNR-controlled mixing (NSTDB-style)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import wfdb

from .data import resample

NOISE_TYPES = ("em", "ma", "bw")


def load_noise(root: Path, fs: float) -> dict[str, np.ndarray]:
    out = {}
    for t in NOISE_TYPES:
        sig, f = wfdb.rdsamp(str(root / "nstdb" / t), channels=[0])
        out[t] = resample(np.nan_to_num(sig[:, 0]), f["fs"], fs)
    return out


def add_noise(x: np.ndarray, noise: np.ndarray, snr_db: float, rng: np.random.Generator,
              fs: float = 128.0) -> np.ndarray:
    """Add a random-offset noise segment scaled so 10*log10(S/N) = snr_db.

    Signal power is estimated as in NSTDB (Moody et al.): from the peak-to-peak QRS amplitude,
    approximated robustly by the 99th-1st percentile range of the band-limited signal per 10 s,
    S = (pp/ ... )^2/8 (sinusoid-equivalent) ; noise power is its variance.
    """
    n = len(x)
    L = len(noise)
    if n <= L:
        off = rng.integers(0, L - n + 1)
        nz = noise[off:off + n]
    else:
        reps = int(np.ceil(n / L)) + 1
        off = rng.integers(0, L)
        nz = np.tile(noise, reps)[off:off + n]
    nz = nz - nz.mean()
    seg = int(10 * fs)
    pps = [np.percentile(x[i:i + seg], 99.5) - np.percentile(x[i:i + seg], 0.5)
           for i in range(0, max(1, n - seg + 1), seg)] or [np.ptp(x)]
    pp = float(np.median(pps))
    s_pow = (pp ** 2) / 8.0
    n_pow = float(np.var(nz)) + 1e-12
    scale = np.sqrt(s_pow / (n_pow * 10 ** (snr_db / 10)))
    return (x + scale * nz).astype(np.float32)
