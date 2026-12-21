"""Beat classifier v3 on synthetic signals: feature shapes, NaN handling, v2-block equivalence, decision rule."""
import numpy as np

from afib_detect import beatclass as B2
from afib_detect import beatclass_v3 as B3

FS = 128.0


def synth(n_beats=120, rr=0.8, pvc_every=10, seed=0):
    rng = np.random.default_rng(seed)
    beats, t = [], 1.0
    for k in range(n_beats):
        early = (k % pvc_every == pvc_every - 1)
        t += rr * (0.6 if early else 1.0) + rng.normal(0, 0.01)
        beats.append((int(t * FS), early))
    n = int((t + 2) * FS)
    x = 0.02 * rng.standard_normal(n).astype(np.float32)
    for b, early in beats:
        w = np.arange(-12, 20)
        shape = (-1.2 * np.exp(-((w - 2) / 5.0) ** 2)) if early else np.exp(-(w / 2.0) ** 2)
        x[b - 12:b + 20] += shape.astype(np.float32)
        if not early:
            x[b - 26:b - 18] += 0.15                      # P wave before normal beats only
    return x, np.array([b for b, _ in beats]), np.array([5 if e else 1 for _, e in beats]), \
        np.array([e for _, e in beats])


def test_feature_matrix_shape_and_finite_core():
    x, beats, types, _ = synth()
    X = B3.beat_features(x, beats, types, FS)
    assert X.shape == (len(beats), len(B3.FEATURE_NAMES))
    assert X.dtype == np.float32
    assert not np.isinf(X).any()
    mid = X[40:80]
    assert np.isfinite(mid[:, B3.FEATURE_NAMES.index("g_corr")]).all()
    assert np.isfinite(mid[:, B3.FEATURE_NAMES.index("pre_rec")]).all()


def test_v2_block_matches_v2_implementation():
    x, beats, types, _ = synth(seed=1)
    X3 = B3.beat_features(x, beats, types, FS)[:, :len(B3.V2_NAMES)]
    X2 = B2.beat_features(x, beats, types, FS)
    both = np.isfinite(X3) & np.isfinite(X2)
    assert np.array_equal(np.isnan(X3), np.isnan(X2))
    assert np.allclose(X3[both], X2[both], rtol=1e-4, atol=1e-5)


def test_features_separate_premature_ventricular_beats():
    x, beats, types, early = synth(seed=2)
    X = B3.beat_features(x, beats, types, FS)
    i_corr, i_pre = B3.FEATURE_NAMES.index("g_corr"), B3.FEATURE_NAMES.index("pre_ctx")
    sl = slice(20, 100)
    assert np.nanmean(X[sl][early[sl], i_corr]) < np.nanmean(X[sl][~early[sl], i_corr]) - 0.5
    assert np.nanmean(X[sl][early[sl], i_pre]) < 0.8 < np.nanmean(X[sl][~early[sl], i_pre])


def test_empty_and_tiny_inputs():
    assert B3.beat_features(np.zeros(1000, np.float32), np.array([], int)).shape == (0, len(B3.FEATURE_NAMES))
    X = B3.beat_features(np.zeros(1000, np.float32), np.array([500]))
    assert X.shape == (1, len(B3.FEATURE_NAMES)) and not np.isinf(X).any()


def test_decision_priority_q_v_f_s_n():
    thr = dict(V=0.5, S=0.5, F=0.5, Q=0.5)
    p = lambda *v: np.array(v, dtype=float)
    #                 p_V                  p_S                  p_F                  p_Q
    out = B3.classify(p(.9, .9, .1, .1, .1), p(.9, .9, .9, .9, .1), p(.9, .9, .9, .1, .1), p(.9, .1, .1, .1, .1), thr)
    assert out.tolist() == [B3.Q_CLASS, B3.V_CLASS, B3.F_CLASS, B3.S_CLASS, B3.N_CLASS]
    off = dict(thr, Q=2.0)                                # reject disabled
    assert B3.classify(p(.9), p(.1), p(.1), p(.9), off).tolist() == [B3.V_CLASS]


def test_window_features_extend_v2():
    beats = np.arange(10, 30 * 128 * 2, 100)
    cls = np.zeros(len(beats), int)
    cls[::7] = B3.F_CLASS
    cls[::11] = B3.Q_CLASS
    st = np.array([0, 30 * 128])
    X = B3.window_features(beats, cls, st, 30 * 128, FS)
    assert X.shape == (2, len(B3.WINDOW_FEATURES))
    assert (X[:, -2:].sum(axis=1) > 0).all()
    assert np.array_equal(np.isnan(X[:, :9]), np.isnan(B2.window_features(beats, cls, st, 30 * 128, FS)))
