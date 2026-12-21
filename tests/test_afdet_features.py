"""C port of the AF-detector features (firmware/afdet) against the Python reference (features.py, pipeline.py,
inference.py, qrs.bandpass). ANSI/AAMI EC57 section 3.3: the device algorithm must perform like the PC one.

Acceptance criteria (device build = default variant):
  * NaN positions identical in every column.
  * RR/HRV, beat-type and count features (23 of 26 base columns and their context medians): bit-exact.
  * Signal-derived features p_coherence, p_corr, qrs_corr (+ context): |c - py| <= 1e-5 + 1e-4 * |py|
    (observed: bit-exact; the margin covers 1-ulp differences of the filter and BLAS summation order).
  * Float-only build (-DAFDET_FLOAT_ONLY, for information): |c - py| <= 1e-4 + 1e-3 * |py|.

Run `PYTHONPATH=src .venv/bin/python tests/test_afdet_features.py` to print the tables in VALIDATION.md.
"""
from __future__ import annotations

import platform
import sys
from pathlib import Path

import numpy as np
import pytest

from afib_detect import afdet_features as A
from afib_detect.features import FEATURE_NAMES, add_context, rr_features
from afib_detect.qrs import bandpass

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_synthetic import synth_ecg  # noqa: E402

FS = 128
W = 30 * FS
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RECORDS = [("mitdb", "100"), ("mitdb", "201"), ("afdb", "04015")]
BASE_NAMES = FEATURE_NAMES + ["frac_pvc", "frac_unknown"]
ALL_NAMES = BASE_NAMES + [f"{n}@ctx{k}" for k in A.CTX_SCALES for n in BASE_NAMES]
SIGNAL_FEATS = {"p_coherence", "p_corr", "qrs_corr"}
IS_SIGNAL = np.array([n.split("@")[0] in SIGNAL_FEATS for n in ALL_NAMES])
TOL = {"default": (1e-5, 1e-4), "f32": (1e-4, 1e-3)}          # (atol, rtol) for signal-derived columns
ARM64_MAC = sys.platform == "darwin" and platform.machine() == "arm64"


# ----------------------------------------------------------------------------------------- reference
def py_window(sig, beats, types, fs=FS):
    """Python base features of one window (features.rr_features + pipeline._det_features extra columns)."""
    f = rr_features(beats, fs, sig)
    ex = np.full(2, np.nan, dtype=np.float32)
    if types is not None and len(types):
        ex[:] = [np.mean(types == 5), np.mean(types == 13)]
    return np.concatenate([f, ex])


def py_features(sig, beats, types):
    """Exactly what the app/EC57 model sees (inference._features for the ptd detector, W = 30 s, k = 1, 3, 10)."""
    from afib_detect.inference import _features
    return _features(sig, beats, types, "ptd", 30, list(A.CTX_SCALES))


def compare(ref, got):
    """Per-column agreement statistics. Returns dict of arrays over columns."""
    ref, got = np.atleast_2d(ref), np.atleast_2d(got)
    nan_r, nan_g = np.isnan(ref), np.isnan(got)
    both = ~nan_r & ~nan_g
    d = np.where(both, np.abs(ref.astype(np.float64) - got), 0.0)
    rel = np.where(both & (ref != 0), d / np.abs(np.where(ref == 0, 1, ref)), np.where(d > 0, np.inf, 0.0))
    return dict(nan_mismatch=(nan_r != nan_g).sum(axis=0), max_abs=d.max(axis=0), max_rel=rel.max(axis=0),
                exact=((ref == got) | (nan_r & nan_g)).mean(axis=0), d=d, ref=ref, nan_ok=nan_r == nan_g)


def within_tol(st, variant):
    """Boolean (windows x columns): NaN pattern identical and value within the column's tolerance."""
    atol, rtol = TOL[variant]
    ref = np.nan_to_num(st["ref"])
    tol = np.where(IS_SIGNAL[: st["d"].shape[1]], atol + rtol * np.abs(ref), 0.0 if variant == "default" else
                   1e-6 + 1e-5 * np.abs(ref))
    return st["nan_ok"] & (st["d"] <= tol)


# ----------------------------------------------------------------------------------------- band-pass
def test_filtfilt_matches_scipy_bandpass():
    rng = np.random.default_rng(3)
    x = (np.cumsum(rng.standard_normal(20000)) * 0.01 + rng.standard_normal(20000) * 0.2).astype(np.float32)
    ref = bandpass(x, FS)
    got = A.filtfilt(x)
    assert got.dtype == np.float32
    assert np.max(np.abs(got - ref)) <= 1e-6 * np.max(np.abs(ref))     # float64 kernel, no contraction
    assert np.mean(got == ref) > 0.999                                   # mostly bit-identical
    if ARM64_MAC:                                                        # same FMA order as scipy's arm64 wheel
        assert np.array_equal(A.filtfilt(x, variant="fma"), ref)
    short = x[:16]                                                       # padlen 15: shortest valid input
    assert np.max(np.abs(A.filtfilt(short) - bandpass(short, FS))) < 1e-6


def test_filtfilt_errors():
    with pytest.raises(ValueError):
        A.filtfilt(np.zeros(15, dtype=np.float32))                       # scipy raises for len <= padlen too
    with pytest.raises(ValueError):
        A.filtfilt(np.zeros(1000, dtype=np.float32), fs=250)


# ----------------------------------------------------------------------------------------- one window
def _cases():
    rng = np.random.default_rng(7)
    x, ref = synth_ecg(np.full(60, 0.8))
    sig = bandpass(x.astype(np.float32), FS)
    xa, refa = synth_ecg(rng.uniform(0.35, 1.3, 90), p_wave=False, seed=2)
    siga = bandpass(xa.astype(np.float32), FS)
    n = len(sig)
    reg = np.arange(40, n - 40, 100)
    yield "regular_constant_rr", sig, reg[:30], None                     # sd2 = 0 -> sd1_sd2 NaN; rr/m on edge
    yield "bin_edges", sig, np.cumsum(np.r_[40, np.tile([96, 128, 160, 128, 112, 144], 6)]), None
    for k in range(6):
        yield f"{k}_beats", sig, ref[3:3 + k], np.full(k, 1, np.uint8)     # NaN boundaries: <3, <4, <5 beats
    yield "sinus_ecg", sig, ref[5:45], rng.choice([1, 5, 13], 40).astype(np.uint8)
    yield "af_like_ecg", siga, refa[2:60], np.ones(58, np.uint8)
    yield "edge_beats", sig, np.array([3, 20, 31, 32, 200, 330, n - 11, n - 10, n - 7, n - 6]), None
    yield "flat_signal", np.zeros(n, np.float32), ref[5:20], np.full(15, 5, np.uint8)   # corr NaN, std == 0
    yield "all_unknown", sig, ref[5:12], np.full(7, 13, np.uint8)
    yield "tachy_150", siga, np.arange(10, 10 + 150 * 26, 26), None                     # 150 beats / 30 s
    for s in range(20):
        r = rng.integers(20, 260, rng.integers(4, 80))
        yield f"random_{s}", siga, np.cumsum(r)[np.cumsum(r) < len(siga)], rng.choice([1, 5, 13], len(r)).astype(
            np.uint8)[: np.sum(np.cumsum(r) < len(siga))]


@pytest.mark.parametrize("name,sig,beats,types", list(_cases()), ids=[c[0] for c in _cases()])
def test_window_features_match_python(name, sig, beats, types):
    ref = py_window(sig, beats, types)
    got = A.window_features(sig, beats, types, FS)
    st = compare(ref, got)
    assert st["nan_mismatch"].sum() == 0, [BASE_NAMES[j] for j in np.flatnonzero(st["nan_mismatch"])]
    assert within_tol(st, "default").all(), {BASE_NAMES[j]: (float(ref[j]), float(got[j]))
                                             for j in np.flatnonzero(~within_tol(st, "default")[0])}
    st32 = compare(ref, A.window_features(sig, beats, types, FS, variant="f32"))
    assert within_tol(st32, "f32").all()


def test_window_features_rejects_too_many_beats():
    with pytest.raises(ValueError):
        A.window_features(np.zeros(W, np.float32), np.arange(300) * 10, None, FS)


# ----------------------------------------------------------------------------------------- context
@pytest.mark.parametrize("n_rows", [1, 2, 5, 21, 40])
def test_context_matches_add_context(n_rows):
    rng = np.random.default_rng(n_rows)
    base = rng.standard_normal((n_rows, A.N_BASE)).astype(np.float32)
    base[rng.random(base.shape) < 0.3] = np.nan
    base[:, 5] = np.nan                                                 # all-NaN column -> NaN
    base[:, 6] = 1.0                                                    # ties
    ref = np.hstack([base] + [add_context(base, k)[:, A.N_BASE:] for k in A.CTX_SCALES])
    got = A.context(base)
    np.testing.assert_array_equal(np.isnan(ref), np.isnan(got))
    np.testing.assert_array_equal(np.nan_to_num(ref), np.nan_to_num(got))


def test_record_path_on_synthetic_ecg():
    rng = np.random.default_rng(11)
    x, ref = synth_ecg(np.r_[np.full(200, 0.8), rng.uniform(0.35, 1.3, 300), np.full(200, 0.9)], seed=4)
    x = x.astype(np.float32)
    types = rng.choice([1, 5, 13], len(ref), p=[0.9, 0.07, 0.03]).astype(np.uint8)
    py = py_features(bandpass(x, FS), ref, types)
    c = A.features(x, ref, types)
    assert py.shape == c.shape == (len(x) // W, A.N_FEATURES)
    assert within_tol(compare(py, c), "default").all()


# ----------------------------------------------------------------------------------------- real records
def load(db, rec):
    if not (DATA / db / f"{rec}.hea").exists():
        pytest.skip(f"{db}/{rec} not under data/")
    from afib_detect import data as D
    from afib_detect.beatdet import ptd_detect
    r = D.load_record(db, rec, DATA, FS, cache=False)          # never writes data/cache
    q, t = ptd_detect(r.signal, FS)
    return r.signal, q, t


def record_comparison(db, rec, variants=("default", "f32")):
    x, q, t = load(db, rec)
    py = py_features(bandpass(x, FS), q, t)
    return py, {v: compare(py, A.features(x, q, t, variant=v)) for v in variants}


@pytest.mark.parametrize("db,rec", RECORDS, ids=[f"{d}_{r}" for d, r in RECORDS])
def test_real_record_device_path(db, rec):
    py, sts = record_comparison(db, rec)
    st = sts["default"]
    assert py.shape[1] == A.N_FEATURES and py.shape[0] > 0
    assert st["nan_mismatch"].sum() == 0
    assert (st["max_abs"][~IS_SIGNAL] == 0).all(), "RR / type features must be bit-exact"
    assert within_tol(st, "default").all()
    assert within_tol(sts["f32"], "f32").mean() >= 0.999


@pytest.mark.parametrize("db,rec", RECORDS, ids=[f"{d}_{r}" for d, r in RECORDS])
def test_real_record_features_on_python_signal_are_exact(db, rec):
    """Feature code alone (same band-passed input): bit-exact on this platform."""
    x, q, t = load(db, rec)
    sig = bandpass(x, FS)
    py = py_features(sig, q, t)
    c = A.context(A.record_features(sig, q, t, FS))
    np.testing.assert_array_equal(np.isnan(py), np.isnan(c))
    assert (st := compare(py, c))["max_abs"][~IS_SIGNAL].max() == 0
    assert within_tol(st, "default").all()


# ----------------------------------------------------------------------------------------- streaming filter
def segmented_features(x, q, t, margin_s, variant="default"):
    """Device without a whole-record buffer: band-pass each window with margin_s seconds on either side."""
    n, m = len(x), int(margin_s * FS)
    nw = n // W if n >= W else 0
    base = np.empty((nw, A.N_BASE), np.float32)
    for i in range(nw):
        s = i * W
        a, b = max(0, s - m), min(n, s + W + m)
        sig = A.filtfilt(x[a:b], FS, variant)
        lo, hi = np.searchsorted(q, [s, s + W])
        base[i] = A.window_features(sig, q[lo:hi] - a, t[lo:hi], FS, variant)
    return A.context(base, variant)


@pytest.mark.parametrize("db,rec", RECORDS[:1], ids=["mitdb_100"])
def test_segmented_filter_effect_is_small(db, rec):
    x, q, t = load(db, rec)
    py = py_features(bandpass(x, FS), q, t)
    st = compare(py, segmented_features(x, q, t, 5.0))
    assert st["nan_mismatch"].sum() == 0
    assert (st["max_abs"][~IS_SIGNAL] == 0).all()
    assert within_tol(st, "f32").mean() >= 0.99


# ----------------------------------------------------------------------------------------- report
def _report():
    """Tables for firmware/afdet/VALIDATION.md."""
    rows = {v: [] for v in ("default", "f32")}
    seg = {m: [] for m in (1.0, 2.0, 5.0, 10.0)}
    for db, rec in RECORDS:
        if not (DATA / db / f"{rec}.hea").exists():
            print(f"skip {db}/{rec}")
            continue
        py, sts = record_comparison(db, rec)
        for v, st in sts.items():
            rows[v].append((f"{db}/{rec}", py.shape[0], st, within_tol(st, v)))
        x, q, t = load(db, rec)
        for m in seg:
            st = compare(py, segmented_features(x, q, t, m))
            seg[m].append((f"{db}/{rec}", py.shape[0], st, within_tol(st, "default")))
    for v, rs in rows.items():
        nwin = sum(r[1] for r in rs)
        print(f"\n### variant {v}: {nwin} windows ({', '.join(f'{r[0]} {r[1]}' for r in rs)})")
        print("| feature | max abs err | max rel err | bit-exact | within tol | NaN mismatches |")
        print("|---|---|---|---|---|---|")
        for j, name in enumerate(BASE_NAMES):
            cols = [j + A.N_BASE * s for s in range(1 + len(A.CTX_SCALES))]
            ma = max(r[2]["max_abs"][cols].max() for r in rs)
            mr = max(r[2]["max_rel"][cols].max() for r in rs)
            ex = sum(r[2]["exact"][cols].mean() * r[1] for r in rs) / nwin
            wt = sum(r[3][:, cols].mean() * r[1] for r in rs) / nwin
            nm = sum(int(r[2]["nan_mismatch"][cols].sum()) for r in rs)
            print(f"| {name} | {ma:.3g} | {mr:.3g} | {100 * ex:.3f} % | {100 * wt:.3f} % | {nm} |")
        allw = sum(r[3].all(axis=1).sum() for r in rs)
        print(f"\nwindows with all 104 columns within tolerance: {allw}/{nwin} ({100 * allw / nwin:.3f} %)")
    print("\n### segmented band-pass (per-window filtfilt with margins), device build")
    print("| margin | max abs err (signal features) | max rel err | bit-exact columns (signal) | windows all-in-tol |")
    print("|---|---|---|---|---|")
    for m, rs in seg.items():
        nwin = sum(r[1] for r in rs)
        ma = max(r[2]["max_abs"][IS_SIGNAL].max() for r in rs)
        mr = max(r[2]["max_rel"][IS_SIGNAL].max() for r in rs)
        ex = sum(r[2]["exact"][IS_SIGNAL].mean() * r[1] for r in rs) / nwin
        rr = max(r[2]["max_abs"][~IS_SIGNAL].max() for r in rs)
        allw = sum(r[3].all(axis=1).sum() for r in rs)
        print(f"| {m:g} s | {ma:.3g} | {mr:.3g} | {100 * ex:.2f} % (RR max err {rr:g}) | "
              f"{allw}/{nwin} ({100 * allw / nwin:.2f} %) |")


if __name__ == "__main__":
    _report()
