"""Python wrapper around the OSEA / newOseaClassifier beat detector + classifier (subprocess).

The GPL-2 C sources (https://github.com/ruipimenta/newOseaClassifier, derived from Patrick S. Hamilton's OSEA)
are NOT included in this repository. scripts/build_osea.sh clones them into reference/ and links them with
tools_src/osea_driver.c into a local binary that we call through a pipe (no code is copied or linked into
this Python package).
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np

from .data import resample

OSEA_FS = 200
ROOT = Path(__file__).resolve().parents[2]


def osea_binary(variant: str = "new") -> Path | None:
    p = Path(os.environ.get("OSEA_BIN_DIR", ROOT / "tools" / "osea")) / f"osea_{variant}"
    return p if p.exists() else None


def osea_detect(x: np.ndarray, fs: float, variant: str = "new") -> tuple[np.ndarray, np.ndarray]:
    """Run OSEA on a signal in mV. Returns (beat sample indices at fs, WFDB beat codes: 1 N, 5 PVC, 13 Q)."""
    b = osea_binary(variant)
    if b is None:
        raise FileNotFoundError("OSEA binary not found; run scripts/build_osea.sh")
    x200 = resample(np.asarray(x, dtype=np.float64), fs, OSEA_FS)
    ints = np.clip(np.round(x200 * 200), -32768, 32767).astype("<i2")
    p = subprocess.run([str(b)], input=ints.tobytes(), capture_output=True, check=True)
    lines = p.stdout.decode().split()
    if not lines:
        return np.array([], dtype=int), np.array([], dtype=int)
    a = np.array(lines, dtype=int).reshape(-1, 2)
    idx = np.round(a[:, 0] * fs / OSEA_FS).astype(int)
    ok = (idx >= 0) & (idx < len(x))
    return idx[ok], a[ok, 1]


def refine_peaks(x: np.ndarray, q: np.ndarray, fs: float, w_s: float = 0.05) -> np.ndarray:
    from .qrs import bandpass
    if len(q) == 0:
        return q
    w = int(w_s * fs)
    f = np.abs(bandpass(x, fs, 5, 30))
    return np.array([max(0, i - w) + int(np.argmax(f[max(0, i - w):i + w + 1])) for i in q])


def cached_osea(key: str, x: np.ndarray, fs: float, root: Path, variant: str = "new"):
    p = root / "cache" / f"osea_{variant}_fs{int(fs)}" / f"{key}.npz"
    if p.exists():
        z = np.load(p)
        return z["beats"], z["types"]
    q, t = osea_detect(x, fs, variant)
    q = refine_peaks(x, q, fs)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, beats=q, types=t)
    return q, t
