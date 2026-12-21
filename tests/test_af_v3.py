import numpy as np
import pytest

from afib_detect import af_v3 as A


def test_hysteresis_equal_thresholds_is_plain_threshold():
    p = np.array([0.1, 0.7, 0.5, 0.8, 0.2])
    assert np.array_equal(A.hysteresis(p, 0.6, 0.6), p >= 0.6)


def test_hysteresis_holds_state_between_thresholds():
    p = np.array([0.5, 0.7, 0.5, 0.45, 0.3, 0.5, 0.7])
    # on at 0.6, stays on while >= 0.4, off below 0.4, needs >= 0.6 again to switch on
    assert A.hysteresis(p, 0.6, 0.4).tolist() == [False, True, True, True, False, False, True]


def test_hysteresis_rejects_off_above_on():
    with pytest.raises(ValueError):
        A.hysteresis(np.zeros(3), 0.5, 0.6)


def test_rr_pattern_separates_bigeminy_from_af():
    rng = np.random.default_rng(0)
    bigeminy = np.tile([0.5, 0.9], 15)
    af = rng.uniform(0.4, 1.0, 30)
    fb, fa = A.rr_pattern(bigeminy), A.rr_pattern(af)
    names = A.RR_PATTERN_FEATURES
    assert fb[names.index("rr_ac1")] < -0.9 < fa[names.index("rr_ac1")]
    assert fb[names.index("rr_alt_frac")] > 0.95 > fa[names.index("rr_alt_frac")]


def test_context_causal_uses_no_future_windows():
    X = np.arange(10, dtype=float)[:, None]
    out = A.context_causal(X, 2)
    X2 = X.copy()
    X2[6:] = 1e6                       # changing the future must not change earlier outputs
    assert np.array_equal(A.context_causal(X2, 2)[:6], out[:6])
