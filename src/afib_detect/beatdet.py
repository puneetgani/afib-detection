"""Python binding (ctypes) for our own beat detector + classifier in firmware/beatdet/ (MIT, MCU-ready C).

The very same C file is compiled here as a shared library for training/evaluation and on the ESP32 for
deployment, so the beats the model is trained on are bit-for-bit the beats the device will see.
Detector name in the pipeline: "ptd".
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "firmware" / "beatdet" / "beatdet.c"
LIB_DIR = Path(os.environ.get("BEATDET_LIB_DIR", ROOT / "tools" / "beatdet"))


def build(force: bool = False) -> Path:
    """Compile firmware/beatdet/beatdet.c into a shared library (rebuilt when the C source changes)."""
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    lib = LIB_DIR / f"libbeatdet{ext}"
    deps = [SRC, SRC.with_suffix(".h")]
    if force or not lib.exists() or lib.stat().st_mtime < max(d.stat().st_mtime for d in deps):
        LIB_DIR.mkdir(parents=True, exist_ok=True)
        cc = os.environ.get("CC", "cc")
        tmp = lib.with_name(f".{lib.name}.{os.getpid()}")      # compile aside, then rename atomically, so
        subprocess.run([cc, "-O2", "-std=c99", "-Wall", "-Wextra", "-shared", "-fPIC", str(SRC), "-o", str(tmp),
                        "-lm"], check=True)                       # parallel workers never load a partial file
        os.replace(tmp, lib)
    return lib


@lru_cache(maxsize=1)
def _lib():
    lib = ctypes.CDLL(str(build()))
    lib.bd_run.restype = ctypes.c_int
    lib.bd_run.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int32, ctypes.c_float,
                           ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint8), ctypes.c_int32]
    return lib


def ptd_detect(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Beats (sample indices at fs) and WFDB beat codes (1 normal, 5 PVC, 13 unknown) for a signal in mV."""
    x = np.ascontiguousarray(np.nan_to_num(np.asarray(x, dtype=np.float32)))
    cap = int(len(x) / fs * 5) + 16                      # <= 300 bpm
    s = np.zeros(cap, dtype=np.int32)
    t = np.zeros(cap, dtype=np.uint8)
    n = _lib().bd_run(x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(x), float(fs),
                      s.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), t.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                      cap)
    if n < 0:
        raise ValueError(f"unsupported sampling rate {fs}")
    return s[:n].astype(np.int64), t[:n].astype(np.int64)


def cached_ptd(key: str, x: np.ndarray, fs: float, root: Path):
    """Clean-signal detections cached per record; the cache is keyed by the C source's mtime."""
    tag = int(SRC.stat().st_mtime)
    p = root / "cache" / f"ptd_fs{int(fs)}" / f"{key}.npz"
    if p.exists():
        z = np.load(p)
        if int(z["tag"]) == tag:
            return z["beats"], z["types"]
    q, t = ptd_detect(x, fs)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, beats=q, types=t, tag=tag)
    return q, t


PARAM_NAMES = ["th_frac", "sb_factor", "twave_ratio", "match_corr", "wide_ms", "premature", "noise_lim", "loose_corr", "debug"]


def set_params(**kw) -> dict:
    """Override detector/classifier tunables (applied to subsequent ptd_detect calls in this process)."""
    lib = _lib()
    cur = (ctypes.c_float * len(PARAM_NAMES))()
    lib.bd_get_params(cur)
    vals = list(cur)
    for k, v in kw.items():
        vals[PARAM_NAMES.index(k)] = float(v)
    lib.bd_set_params((ctypes.c_float * len(vals))(*vals), len(vals))
    return dict(zip(PARAM_NAMES, vals))
