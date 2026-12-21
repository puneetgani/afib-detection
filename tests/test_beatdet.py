"""Tests for our own beat detector / classifier (firmware/beatdet via ctypes), on synthetic ECG."""
import numpy as np
import pytest

from afib_detect.beatdet import ptd_detect
from afib_detect.wfdb_eval import qrs_compare

from test_synthetic import synth_ecg


def detect_score(x, ref, fs):
    q, t = ptd_detect(x, fs)
    keep = ref > 5 * fs                           # ignore the start-up period, as in EC57
    c = qrs_compare(ref[keep], q[q > 5 * fs], fs)
    return c, q, t


@pytest.mark.parametrize("fs", [128, 250, 360])
def test_regular_rhythm_any_sampling_rate(fs):
    x, ref = synth_ecg(np.full(80, 0.8), fs=fs)
    c, q, t = detect_score(x, ref, fs)
    assert c["sensitivity"] > 0.99 and c["ppv"] > 0.99
    d = np.abs(q[:, None] - ref[None, :]).min(axis=1)  # R peak within one sample of the true peak
    assert np.median(d) <= 1


def test_irregular_af_like_rhythm():
    rng = np.random.default_rng(1)
    x, ref = synth_ecg(rng.uniform(0.4, 1.2, 150), p_wave=False)
    c, _, _ = detect_score(x, ref, 128)
    assert c["sensitivity"] > 0.98 and c["ppv"] > 0.98


def test_beats_in_learning_period_are_not_lost():
    x, ref = synth_ecg(np.full(30, 0.75))
    q, _ = ptd_detect(x, 128)
    first = ref[ref < 2 * 128]
    assert all(np.abs(q - r).min() <= 2 for r in first[1:])   # beats inside the 2-s learning phase are reported


def test_amplitude_and_polarity_invariance():
    x, ref = synth_ecg(np.full(60, 0.9))
    for scale in (0.2, 5.0, -1.0):
        c, _, _ = detect_score(scale * x, ref, 128)
        assert c["sensitivity"] > 0.99 and c["ppv"] > 0.99


def test_wide_premature_beats_classified_as_pvc():
    fs = 128
    rr = np.full(120, 0.8)
    pvc_idx = np.arange(20, 118, 7)
    rr[pvc_idx] = 0.5                                  # premature
    rr[pvc_idx + 1] = 1.1                              # compensatory pause
    x, ref = synth_ecg(rr, fs=fs)
    t = np.arange(len(x)) / fs
    for k in pvc_idx:                                  # replace the narrow QRS by a wide, inverted one
        tb = ref[k] / fs
        x -= 1.2 * np.exp(-((t - tb) ** 2) / (2 * 0.012 ** 2))
        x += -1.4 * np.exp(-((t - tb) ** 2) / (2 * 0.045 ** 2))
    q, types = ptd_detect(x, fs)
    is_pvc = np.zeros(len(ref), bool); is_pvc[pvc_idx] = True
    near = np.array([int(np.argmin(np.abs(q - r))) for r in ref])
    ok = np.abs(q[near] - ref) <= 0.15 * fs
    got = types[near]
    assert np.mean(got[is_pvc & ok] == 5) > 0.8                    # PVC sensitivity
    assert np.mean(got[~is_pvc & ok][20:] == 1) > 0.95             # normal beats stay normal after learning


def test_flat_and_short_signals_do_not_crash():
    assert len(ptd_detect(np.zeros(128 * 10), 128)[0]) == 0
    assert len(ptd_detect(np.zeros(10), 128)[0]) == 0
    with pytest.raises(ValueError):
        ptd_detect(np.zeros(1000), 20)
