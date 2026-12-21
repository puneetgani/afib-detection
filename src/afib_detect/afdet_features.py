"""Python binding (ctypes) for the C port of the AF-detector features in firmware/afdet/ (MIT, MCU-ready C).

The same C file is compiled here as a shared library and on the ESP32, so the PC can verify that the device
computes the features the model was trained on (ANSI/AAMI EC57 section 3.3; see firmware/afdet/VALIDATION.md).

Builds of the same source (variant argument):
  "default"  libafdet.dylib      the device build: float64 accumulation where numpy uses float64
  "f32"      libafdet_f32.dylib  -DAFDET_FLOAT_ONLY: float32 everywhere (ESP32 hardware FPU only)
  "fma"      libafdet_fma.dylib  -DAFDET_FILT_FMA: band-pass kernel with the FMA contraction of scipy's arm64
                                 wheel, to show bit-exact agreement of the filter with the reference platform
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
SRC = ROOT / "firmware" / "afdet" / "afdet_features.c"
LIB_DIR = Path(os.environ.get("AFDET_LIB_DIR", ROOT / "tools" / "afdet"))

N_BASE = 26
N_FEATURES = 104
CTX_SCALES = (1, 3, 10)
FILT_FS = 128
FILT_PADLEN = 15

_f32p = ctypes.POINTER(ctypes.c_float)
_i32p = ctypes.POINTER(ctypes.c_int32)
_u8p = ctypes.POINTER(ctypes.c_uint8)


VARIANTS = {"default": [], "f32": ["-DAFDET_FLOAT_ONLY"], "fma": ["-DAFDET_FILT_FMA"]}


def build(variant: str = "default", force: bool = False) -> Path:
    """Compile firmware/afdet/afdet_features.c into a shared library (rebuilt when the C source changes)."""
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    lib = LIB_DIR / f"libafdet{'' if variant == 'default' else '_' + variant}{ext}"
    deps = [SRC, SRC.with_suffix(".h")]
    if force or not lib.exists() or lib.stat().st_mtime < max(d.stat().st_mtime for d in deps):
        LIB_DIR.mkdir(parents=True, exist_ok=True)
        cc = os.environ.get("CC", "cc")
        tmp = lib.with_name(f".{lib.name}.{os.getpid()}")      # compile aside, then rename atomically
        flags = ["-O2", "-std=c99", "-Wall", "-Wextra", "-ffp-contract=off", "-shared", "-fPIC"]
        flags += VARIANTS[variant]
        subprocess.run([cc, *flags, str(SRC), "-o", str(tmp), "-lm"], check=True)
        os.replace(tmp, lib)
    return lib


@lru_cache(maxsize=4)
def _lib(variant: str = "default"):
    lib = ctypes.CDLL(str(build(variant)))
    lib.afdet_work_size.restype = ctypes.c_int32
    lib.afdet_acc_size.restype = ctypes.c_int32
    lib.afdet_filtfilt.restype = ctypes.c_int
    lib.afdet_filtfilt.argtypes = [_f32p, ctypes.c_int32, ctypes.c_float, _f32p, ctypes.c_void_p]
    lib.afdet_window_features.restype = ctypes.c_int
    lib.afdet_window_features.argtypes = [ctypes.c_void_p, _f32p, ctypes.c_int32, _i32p, _u8p, ctypes.c_int32,
                                          ctypes.c_float, _f32p]
    lib.afdet_n_windows.restype = ctypes.c_int32
    lib.afdet_n_windows.argtypes = [ctypes.c_int32, ctypes.c_int32]
    lib.afdet_record_features.restype = ctypes.c_int32
    lib.afdet_record_features.argtypes = [ctypes.c_void_p, _f32p, ctypes.c_int32, _i32p, _u8p, ctypes.c_int32,
                                          ctypes.c_float, ctypes.c_int32, _f32p]
    lib.afdet_context_matrix.restype = None
    lib.afdet_context_matrix.argtypes = [_f32p, ctypes.c_int32, _f32p]
    return lib


def _work(lib):
    return ctypes.create_string_buffer(lib.afdet_work_size())


def _f32(x):
    return np.ascontiguousarray(np.asarray(x, dtype=np.float32))


def filtfilt(x: np.ndarray, fs: float = FILT_FS, variant: str = "default") -> np.ndarray:
    """C equivalent of afib_detect.qrs.bandpass(x, 128) (float32 in, float32 out)."""
    lib = _lib(variant)
    x = _f32(x)
    y = np.empty_like(x)
    work = np.empty(len(x) + 2 * FILT_PADLEN, dtype=np.float32 if variant == "f32" else np.float64)
    rc = lib.afdet_filtfilt(x.ctypes.data_as(_f32p), len(x), float(fs), y.ctypes.data_as(_f32p),
                            work.ctypes.data_as(ctypes.c_void_p))
    if rc == -2:
        raise ValueError(f"band-pass coefficients are only available for fs = {FILT_FS} Hz")
    if rc:
        raise ValueError(f"signal too short for filtfilt (needs > {FILT_PADLEN} samples)")
    return y


def _beats_types(beats, types):
    b = np.ascontiguousarray(np.asarray(beats, dtype=np.int32))
    t = None if types is None else np.ascontiguousarray(np.asarray(types, dtype=np.uint8))
    return b, t


def window_features(sig: np.ndarray, beats: np.ndarray, types: np.ndarray | None, fs: float,
                    variant: str = "default") -> np.ndarray:
    """26 base features of one window (beats: sorted indices into sig, all inside the window)."""
    lib = _lib(variant)
    sig = _f32(sig)
    b, t = _beats_types(beats, types)
    out = np.empty(N_BASE, dtype=np.float32)
    rc = lib.afdet_window_features(_work(lib), sig.ctypes.data_as(_f32p), len(sig), b.ctypes.data_as(_i32p),
                                   None if t is None else t.ctypes.data_as(_u8p), len(b), float(fs),
                                   out.ctypes.data_as(_f32p))
    if rc:
        raise ValueError(f"afdet_window_features failed ({rc})")
    return out


def record_features(sig: np.ndarray, beats: np.ndarray, types: np.ndarray | None, fs: float, win_s: float = 30.0,
                    variant: str = "default") -> np.ndarray:
    """Base features (n_windows x 26) of 30-s windows, like pipeline._det_features(..., ctx_k=0)."""
    lib = _lib(variant)
    sig = _f32(sig)
    b, t = _beats_types(beats, types)
    w = int(win_s * fs)
    nw = lib.afdet_n_windows(len(sig), w)
    out = np.empty((max(nw, 0), N_BASE), dtype=np.float32)
    rc = lib.afdet_record_features(_work(lib), sig.ctypes.data_as(_f32p), len(sig), b.ctypes.data_as(_i32p),
                                   None if t is None else t.ctypes.data_as(_u8p), len(b), float(fs), w,
                                   out.ctypes.data_as(_f32p))
    if rc < 0:
        raise ValueError(f"afdet_record_features failed ({rc})")
    return out


def context(base: np.ndarray, variant: str = "default") -> np.ndarray:
    """104-column model input from base rows of consecutive windows (inference._features with ks = 1, 3, 10)."""
    lib = _lib(variant)
    base = np.ascontiguousarray(base, dtype=np.float32)
    out = np.empty((len(base), N_FEATURES), dtype=np.float32)
    lib.afdet_context_matrix(base.ctypes.data_as(_f32p), len(base), out.ctypes.data_as(_f32p))
    return out


def features(x_raw: np.ndarray, beats: np.ndarray, types: np.ndarray | None, fs: float = FILT_FS,
             win_s: float = 30.0, variant: str = "default") -> np.ndarray:
    """Whole device path from the raw (128 Hz) ECG: band-pass -> base features -> context (n_windows x 104)."""
    sig = filtfilt(x_raw, fs, variant)
    return context(record_features(sig, beats, types, fs, win_s, variant), variant)
