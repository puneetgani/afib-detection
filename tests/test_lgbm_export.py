"""Equivalence of the LightGBM -> C export (scripts/export_lgbm_c.py) with lightgbm.Booster.predict.

EC57 section 3.3 evidence: the C model compiled for the device (float32 inputs) must reproduce the PC model.
The generated C is compiled here as a shared library and compared on (a) adversarial random inputs (NaN,
zeros, values exactly at / one ulp around every split threshold) and (b) the real cached feature matrices
(clean + NSTDB-noisy) rebuilt exactly as scripts/train_ptd.py recontext() does.

Run:  PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_lgbm_export.py
Set LGBM_EXPORT_REPORT=<file.json> to dump the measured numbers (used for firmware/afdet_model/VALIDATION.md).
"""
from __future__ import annotations

import ctypes
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "A_ptd_w30_ctx1-3-10.txt"
FEAT_DIR = ROOT / "data" / "cache" / "features_ptd"
CONTEXT_KS = [1, 3, 10]
NB = 26                     # base columns (len(FEATURE_NAMES) + 2), as scripts/train_ptd.py recontext()
DECISION_THR = 0.32
TOL = 1e-5
REPORT: dict = {}

lgb = pytest.importorskip("lightgbm")
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason=f"{MODEL.name} not present")


def _load_exporter():
    spec = importlib.util.spec_from_file_location("export_lgbm_c", ROOT / "scripts" / "export_lgbm_c.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["export_lgbm_c"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    if shutil.which(os.environ.get("CC", "cc")) is None:
        pytest.skip("no C compiler")
    exp = _load_exporter()
    out = tmp_path_factory.mktemp("afm")
    info = exp.generate(MODEL, out, "afm")
    lib_path = out / ("libafm" + (".dylib" if sys.platform == "darwin" else ".so"))
    subprocess.run([os.environ.get("CC", "cc"), "-O2", "-std=c99", "-Wall", "-Wextra", "-Werror", "-shared",
                    "-fPIC", str(info["source"]), "-o", str(lib_path), "-lm"], check=True)
    lib = ctypes.CDLL(str(lib_path))
    fp = ctypes.POINTER(ctypes.c_float)
    for fn in ("afm_predict_raw", "afm_predict_proba", "afm_predict_proba_f32"):
        getattr(lib, fn).restype = ctypes.c_float
        getattr(lib, fn).argtypes = [fp]
    lib.afm_predict_leaf_index.restype = None
    lib.afm_predict_leaf_index.argtypes = [fp, ctypes.POINTER(ctypes.c_int16)]
    booster = lgb.Booster(model_file=str(MODEL))
    REPORT["model"] = {k: (v if not isinstance(v, Path) else v.name) for k, v in info.items()}
    return info, lib, booster


def c_predict(lib, X: np.ndarray, n_trees: int):
    X = np.ascontiguousarray(X, dtype=np.float32)
    fp = ctypes.POINTER(ctypes.c_float)
    p, p32, raw = (np.empty(len(X)) for _ in range(3))
    leaves = np.empty((len(X), n_trees), dtype=np.int16)
    for i in range(len(X)):
        row = X[i].ctypes.data_as(fp)
        p[i] = lib.afm_predict_proba(row)
        p32[i] = lib.afm_predict_proba_f32(row)
        raw[i] = lib.afm_predict_raw(row)
        lib.afm_predict_leaf_index(row, leaves[i].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)))
    return p, p32, raw, leaves


def compare(name, exported, X32):
    info, lib, booster = exported
    assert X32.dtype == np.float32 and X32.shape[1] == info["n_features"]
    pl = booster.predict(X32, num_threads=2)
    rl = booster.predict(X32, raw_score=True, num_threads=2)
    ll = booster.predict(X32, pred_leaf=True, num_threads=2)
    p, p32, raw, leaves = c_predict(lib, X32, info["trees"])
    r = dict(rows=int(len(X32)),
             leaf_path_mismatch_rows=int((leaves != ll).any(axis=1).sum()),
             max_abs_dp=float(np.abs(p - pl).max()), max_abs_dp_f32=float(np.abs(p32 - pl).max()),
             max_abs_draw=float(np.abs(raw - rl).max()),
             flips=int(((p >= DECISION_THR) != (pl >= DECISION_THR)).sum()),
             flips_f32=int(((p32 >= DECISION_THR) != (pl >= DECISION_THR)).sum()),
             positives=int((pl >= DECISION_THR).sum()))
    REPORT[name] = r
    assert r["leaf_path_mismatch_rows"] == 0, r
    assert r["max_abs_dp"] < TOL and r["max_abs_dp_f32"] < TOL, r
    assert r["flips"] == 0 and r["flips_f32"] == 0, r
    return r


def _thresholds(booster):
    """{feature: [double thresholds]} from the dumped trees."""
    out: dict[int, list[float]] = {}

    def walk(n):
        if "leaf_value" in n:
            return
        out.setdefault(n["split_feature"], []).append(float(n["threshold"]))
        walk(n["left_child"]); walk(n["right_child"])

    for t in booster.dump_model()["tree_info"]:
        walk(t["tree_structure"])
    return out


def test_random_and_threshold_inputs(exported):
    info, _, booster = exported
    exp = sys.modules["export_lgbm_c"]
    rng = np.random.default_rng(20261217)
    thr = _thresholds(booster)
    nf, n = info["n_features"], 6000
    X = (rng.normal(0, 1, size=(n, nf)) * rng.choice([0.01, 1, 10, 100], size=(n, nf))).astype(np.float32)
    up, dn = np.float32(np.inf), np.float32(-np.inf)
    for f, ts in thr.items():
        cand = []
        for t in ts:
            T = exp.float_floor(t)
            cand += [T, np.nextafter(T, up), np.nextafter(T, dn), np.float32(t)]
        cand = np.array(cand, dtype=np.float32)
        m = rng.random(n) < 0.6                        # 60% of entries sit exactly at/around a split threshold
        X[m, f] = rng.choice(cand, size=m.sum())
    special = np.array([np.nan, 0.0, -0.0, 1e-36, -1e-36, 1e-35, 2e-35, -2e-35, np.inf, -np.inf], dtype=np.float32)
    m = rng.random((n, nf)) < 0.15
    X[m] = rng.choice(special, size=m.sum())
    X[rng.random((n, nf)) < 0.1] = np.nan             # plus plain missing values
    X[:50] = np.nan                                    # all-missing rows
    X[50:100] = 0.0                                    # all-zero rows
    compare("random_threshold", exported, X)


def _real_matrices():
    import afib_detect.features as F
    mats = []
    for p in sorted(FEAT_DIR.glob("*.npz")):
        z = np.load(p)
        for key in z.files:
            if key == "w30_X_ptd" or (key.startswith("noisy_") and key.endswith("_ptd_w30")):
                base = z[key][:, :NB]
                if len(base):
                    mats.append(np.hstack([base] + [F.add_context(base, k)[:, NB:] for k in CONTEXT_KS]))
    return mats


def test_real_feature_matrices(exported):
    if not FEAT_DIR.is_dir() or not any(FEAT_DIR.glob("*.npz")):
        pytest.skip(f"{FEAT_DIR} not present")
    _, _, booster = exported
    mats = _real_matrices()
    X64 = np.vstack(mats)
    X32 = X64.astype(np.float32)
    REPORT["real_nan_fraction"] = float(np.isnan(X64).mean())
    compare("real_features_float32", exported, X32)
    # informative only: PC pipeline feeds float64 features; the device computes them in float32
    p64 = booster.predict(X64, num_threads=2)
    p32 = booster.predict(X32, num_threads=2)
    REPORT["pc_float64_vs_float32_inputs"] = dict(
        max_abs_dp=float(np.abs(p64 - p32).max()),
        flips=int(((p64 >= DECISION_THR) != (p32 >= DECISION_THR)).sum()), rows=int(len(X64)))


def test_rejects_unsupported(tmp_path):
    exp = _load_exporter()
    with pytest.raises(exp.ExportError):
        exp.flatten({"num_class": 3, "objective": "multiclass num_class:3", "max_feature_idx": 1, "tree_info": []})
    cat = {"num_class": 1, "objective": "binary sigmoid:1", "max_feature_idx": 0, "tree_info": [
        {"tree_index": 0, "num_leaves": 2, "num_cat": 1, "tree_structure": {}}]}
    with pytest.raises(exp.ExportError, match="categorical"):
        exp.flatten(cat)
    with pytest.raises(exp.ExportError):
        exp.flatten({"num_class": 1, "objective": "regression", "max_feature_idx": 0, "tree_info": []})


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_float_floor_rule():
    exp = _load_exporter()
    rng = np.random.default_rng(1)
    for t in np.concatenate([rng.normal(0, 100, 20000), [1e-35, -1e-35, 0.0, 1e300, -1e300]]):
        T = exp.float_floor(float(t))
        for x in (np.nextafter(T, np.float32(-np.inf)), T, np.nextafter(T, np.float32(np.inf))):
            assert (x <= T) == (float(x) <= t)


def teardown_module(_):
    path = os.environ.get("LGBM_EXPORT_REPORT")
    if path and REPORT:
        Path(path).write_text(json.dumps(REPORT, indent=1, default=str))
