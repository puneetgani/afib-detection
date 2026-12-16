"""Tests on synthetic ECG-like signals (no PhysioNet data needed)."""
import numpy as np
import pytest

from afib_detect.data import AF, AFL, OTHER, UNKNOWN, rhythm_labels
from afib_detect.features import FEATURE_NAMES, add_context, rr_features, sample_entropy, turning_point_ratio
from afib_detect.metrics import best_threshold, binary_metrics, smooth_probs
from afib_detect.noise import add_noise
from afib_detect.qrs import xqrs_detect
from afib_detect.wfdb_eval import qrs_compare, rhythm_compare, write_rhythm_annotation
from afib_detect.windows import window_labels, window_starts

FS = 128


def synth_ecg(rr, fs=FS, p_wave=True, seed=0):
    """Gaussian-bump ECG: QRS spikes at cumulative RR times, optional P waves 160 ms before each beat."""
    rng = np.random.default_rng(seed)
    t_beats = np.cumsum(rr)
    n = int((t_beats[-1] + 1) * fs)
    t = np.arange(n) / fs
    x = np.zeros(n)
    for tb in t_beats:
        x += 1.2 * np.exp(-((t - tb) ** 2) / (2 * 0.012 ** 2))
        x += 0.3 * np.exp(-((t - tb - 0.3) ** 2) / (2 * 0.05 ** 2))
        if p_wave:
            x += 0.15 * np.exp(-((t - tb + 0.16) ** 2) / (2 * 0.02 ** 2))
    if not p_wave:
        x += 0.05 * np.sin(2 * np.pi * 6.5 * t + rng.uniform(0, 6))
    return x + 0.01 * rng.standard_normal(n), (t_beats * fs).astype(int)


def test_rhythm_labels():
    lab = rhythm_labels(np.array([10, 50, 80]), ["(N", "(AFIB", "(AFL"], 100)
    assert (lab[:10] == UNKNOWN).all() and (lab[10:50] == OTHER).all()
    assert (lab[50:80] == AF).all() and (lab[80:] == AFL).all()


def test_window_labels_drop_ambiguous():
    lab = np.zeros(400, dtype=np.int8)
    lab[150:400] = AF
    st = window_starts(400, 1, 100)
    y, keep, frac = window_labels(lab, st, 100, 0.5)
    assert list(keep) == [True, True, True, True] or list(keep) == [True, True, True, True]
    lab[120:200] = 0  # window 1 now 0% AF (non-AF), window 2 has 100%
    lab[100:120] = AF  # window 1 has 20% AF -> ambiguous
    y, keep, _ = window_labels(lab, st, 100, 0.5)
    assert keep[0] and y[0] == 0
    assert not keep[1]
    assert keep[2] and y[2] == 1


def test_af_features_separate_regular_from_irregular():
    rng = np.random.default_rng(1)
    reg = np.full(40, 0.8) + 0.01 * rng.standard_normal(40)
    irr = rng.uniform(0.4, 1.1, 40)
    xr, br = synth_ecg(reg, p_wave=True)
    xi, bi = synth_ecg(irr, p_wave=False)
    fr, fi = rr_features(br, FS, xr), rr_features(bi, FS, xi)
    i = {n: k for k, n in enumerate(FEATURE_NAMES)}
    assert fi[i["rmssd_norm"]] > 3 * fr[i["rmssd_norm"]]
    assert fi[i["pnn50"]] > fr[i["pnn50"]]
    assert fr[i["p_coherence"]] > fi[i["p_coherence"]]


def test_entropy_and_tpr():
    rng = np.random.default_rng(0)
    assert sample_entropy(np.sin(np.arange(60) / 3), 2) < sample_entropy(rng.standard_normal(60), 2)
    assert abs(turning_point_ratio(rng.standard_normal(3000)) - 1) < 0.1


def test_xqrs_and_comparitor_on_synthetic():
    rr = np.full(60, 0.75)
    x, beats = synth_ecg(rr)
    q = xqrs_detect(x, FS)
    c = qrs_compare(beats, q, FS)
    assert c["sensitivity"] > 0.9 and c["ppv"] > 0.9


def test_add_noise_snr():
    rng = np.random.default_rng(0)
    x, _ = synth_ecg(np.full(30, 0.8))
    noise = rng.standard_normal(100000)
    y0 = add_noise(x, noise, 0, rng)
    y24 = add_noise(x, noise, 24, rng)
    assert np.var(y0 - x) > 100 * np.var(y24 - x)


def test_metrics_and_threshold():
    y = np.array([0, 0, 1, 1])
    m = binary_metrics(y, np.array([0.1, 0.4, 0.6, 0.9]))
    assert m["accuracy"] == 1 and m["auroc"] == 1
    assert 0.4 <= best_threshold(y, np.array([0.1, 0.4, 0.6, 0.9])) <= 0.6
    p = np.array([0, 1, 0, 0, 0], dtype=float)
    assert smooth_probs(p, np.array(["r"] * 5), np.arange(5), 1)[1] == 0


def test_context_shape():
    X = np.arange(20, dtype=np.float32).reshape(10, 2)
    assert add_context(X, 1).shape == (10, 4)


def test_wrann_roundtrip_rhythm_compare(tmp_path):
    fs, n = 100, 10000
    # reference: AF from 3000 to 7000
    import wfdb
    wfdb.wrann("rec", "atr", np.array([0, 3000, 7000]), symbol=["+"] * 3, aux_note=["(N", "(AFIB", "(N"], fs=fs,
               write_dir=str(tmp_path))
    st = np.arange(0, n, 1000)
    yhat = np.array([0, 0, 0, 1, 1, 1, 1, 0, 0, 0])
    write_rhythm_annotation(tmp_path, "rec", fs, n, st, 1000, yhat)
    r = rhythm_compare(str(tmp_path / "rec"), str(tmp_path / "rec"), n=n, fs=fs)
    assert r["dur_se"] == pytest.approx(1.0) and r["dur_ppv"] == pytest.approx(1.0)
    assert r["accuracy"] == pytest.approx(1.0) and r["ep_se"] == 1.0
    yhat2 = np.array([0, 0, 0, 1, 1, 0, 0, 0, 0, 0])
    write_rhythm_annotation(tmp_path, "rec", fs, n, st, 1000, yhat2)
    r2 = rhythm_compare(str(tmp_path / "rec"), str(tmp_path / "rec"), n=n, fs=fs)
    assert r2["dur_se"] == pytest.approx(0.5) and r2["dur_ppv"] == pytest.approx(1.0)
