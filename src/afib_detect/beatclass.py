"""Beat-by-beat classification (AAMI classes N / S / V) for beats found by our detector (firmware/beatdet).

Classes follow EC57 4.2 / AAMI: N = normal, bundle-branch-block and escape beats; S = supraventricular ectopic;
V = ventricular ectopic (PVC). F (fusion) and Q (paced / unclassifiable) are not trained on.

Features per beat (all from the 128-Hz signal band-passed 0.5–40 Hz and the beat times; chosen to be cheap to
compute on an MCU):
  RR timing     pre / post RR, local RR (median of the 8 previous), long RR (median over +-64 beats), ratios
  QRS shape     compared with a dominant-beat template (median of the +-32 neighbouring beats, self excluded):
                correlation, amplitude, residual, width, area, slope, polarity, 8 down-sampled residual samples
  P region      correlation and amplitude of the 250–94 ms pre-R segment against the template's
  detector      the beat detector's own label (PVC / unknown)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import wfdb

N_CLASS, S_CLASS, V_CLASS = 0, 1, 2
CLASS_NAMES = ["N", "S", "V"]
AAMI = {**{c: N_CLASS for c in "NLRBejn"}, **{c: S_CLASS for c in "AaJS"}, **{c: V_CLASS for c in "VEr"}}
QRS_A, QRS_B = 12, 20          # samples before / after R at 128 Hz (-94 .. +156 ms)
P_A, P_B = 32, 12              # P region: 250 .. 94 ms before R
NEIGH = 32                     # template = median of +-32 neighbouring beats
LOCAL_RR, LONG_RR = 8, 64

FEATURE_NAMES = (["rr_pre", "rr_post", "rr_local", "rr_long", "pre_local", "post_local", "pre_post", "pre_long",
                  "post_long", "dpost_pre_long",
                  "corr", "amp_ratio", "resid", "width", "width_ratio", "area_ratio", "polarity", "slope_ratio",
                  "p_corr", "p_amp_ratio", "det_pvc", "det_unknown"]
                 + [f"res{k}" for k in range(8)])


def _segments(sig: np.ndarray, beats: np.ndarray, a: int, b: int) -> np.ndarray:
    out = np.full((len(beats), a + b), np.nan, dtype=np.float32)
    ok = (beats - a >= 0) & (beats + b <= len(sig))
    idx = beats[ok][:, None] + np.arange(-a, b)[None, :]
    out[ok] = sig[idx]
    return out


def _corr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    xc = x - np.nanmean(x, axis=1, keepdims=True)
    yc = y - np.nanmean(y, axis=1, keepdims=True)
    den = np.sqrt(np.sum(xc ** 2, axis=1) * np.sum(yc ** 2, axis=1))
    with np.errstate(all="ignore"):
        return np.where(den > 0, np.sum(xc * yc, axis=1) / den, np.nan)


def _width(seg: np.ndarray) -> np.ndarray:
    m = np.nanmax(np.abs(seg), axis=1, keepdims=True)
    with np.errstate(invalid="ignore"):
        return np.sum(np.abs(seg) > 0.3 * m, axis=1).astype(np.float32)


def _running_median(v: np.ndarray, before: int) -> np.ndarray:
    out = np.full(len(v), np.nan)
    for i in range(len(v)):
        w = v[max(0, i - before):i]
        w = w[np.isfinite(w)]
        if len(w):
            out[i] = np.median(w)
    return out


def beat_features(sig: np.ndarray, beats: np.ndarray, types: np.ndarray | None, fs: float = 128.0,
                  idx: np.ndarray | None = None) -> np.ndarray:
    """Feature matrix (len(idx) x len(FEATURE_NAMES)) for beats[idx] (all beats if idx is None)."""
    beats = np.asarray(beats, dtype=np.int64)
    n = len(beats)
    idx = np.arange(n) if idx is None else np.asarray(idx, dtype=np.int64)
    types = np.ones(n, dtype=np.int64) if types is None else np.asarray(types)
    rr = np.diff(beats) / fs
    pre = np.r_[np.nan, rr]
    post = np.r_[rr, np.nan]
    local = _running_median(pre, LOCAL_RR + 1)       # the 8 previous RR intervals (plus the current pre-RR slot)
    local[np.isnan(local)] = np.nanmedian(rr) if len(rr) else np.nan
    longm = np.full(n, np.nan)
    for i in idx:
        w = rr[max(0, i - LONG_RR):i + LONG_RR]
        longm[i] = np.median(w) if len(w) else np.nan
    segs = _segments(sig, beats, QRS_A, QRS_B)
    psegs = _segments(sig, beats, P_A, -P_B)
    X = np.full((len(idx), len(FEATURE_NAMES)), np.nan, dtype=np.float32)
    with np.errstate(all="ignore"):
        p, q, l, L = pre[idx], post[idx], local[idx], longm[idx]
        X[:, 0:10] = np.c_[p, q, l, L, p / l, q / l, p / q, p / L, q / L, (q - p) / L]
        tm = np.full((len(idx), QRS_A + QRS_B), np.nan, dtype=np.float32)
        pt = np.full((len(idx), P_A - P_B), np.nan, dtype=np.float32)
        for j, i in enumerate(idx):
            nb = np.r_[max(0, i - NEIGH):i, i + 1:min(n, i + 1 + NEIGH)]
            if len(nb):
                tm[j] = np.nanmedian(segs[nb], axis=0)
                pt[j] = np.nanmedian(psegs[nb], axis=0)
        s, ps = segs[idx], psegs[idx]
        tptp = np.nanmax(tm, axis=1) - np.nanmin(tm, axis=1)
        sptp = np.nanmax(s, axis=1) - np.nanmin(s, axis=1)
        X[:, 10] = _corr(s, tm)
        X[:, 11] = sptp / tptp
        X[:, 12] = np.sqrt(np.nanmean((s - tm) ** 2, axis=1)) / tptp
        ws, wt = _width(s), _width(tm)
        X[:, 13] = ws / fs
        X[:, 14] = ws / wt
        X[:, 15] = np.nansum(np.abs(s), axis=1) / np.nansum(np.abs(tm), axis=1)
        X[:, 16] = np.sign(s[:, QRS_A]) * np.sign(tm[:, QRS_A])
        X[:, 17] = np.nanmax(np.abs(np.diff(s, axis=1)), axis=1) / np.nanmax(np.abs(np.diff(tm, axis=1)), axis=1)
        X[:, 18] = _corr(ps, pt)
        X[:, 19] = (np.nanmax(ps, axis=1) - np.nanmin(ps, axis=1)) / (np.nanmax(pt, axis=1) - np.nanmin(pt, axis=1))
        X[:, 20] = (types[idx] == 5).astype(np.float32)
        X[:, 21] = (types[idx] == 13).astype(np.float32)
        X[:, 22:30] = ((s - tm) / tptp[:, None])[:, ::4]
    X[~np.isfinite(X)] = np.nan
    return X


def reference_labels(db: str, rec: str, root: Path, fs: float = 128.0) -> tuple[np.ndarray, np.ndarray]:
    """Reference beat times (at fs) and AAMI classes (-1 for F / Q / other) from the record's .atr."""
    base = str(root / db / rec)
    a = wfdb.rdann(base, "atr")
    fs0 = float(wfdb.rdheader(base).fs)
    sym = np.array(a.symbol)
    is_beat = np.isin(sym, list("NLRBAaJSVrFejnE/fQ?"))
    cls = np.array([AAMI.get(s, -1) for s in sym[is_beat]], dtype=np.int64)
    return np.round(a.sample[is_beat] * fs / fs0).astype(np.int64), cls


def match_labels(beats: np.ndarray, ref_s: np.ndarray, ref_c: np.ndarray, fs: float = 128.0,
                 window_s: float = 0.15) -> np.ndarray:
    """Class of the nearest reference beat within 150 ms for each detected beat; -2 if none (false detection)."""
    out = np.full(len(beats), -2, dtype=np.int64)
    if len(ref_s) < 2:
        return out
    pos = np.clip(np.searchsorted(ref_s, beats), 1, len(ref_s) - 1)
    left, right = ref_s[pos - 1], ref_s[pos]
    near = np.where(np.abs(beats - left) <= np.abs(right - beats), pos - 1, pos)
    ok = np.abs(ref_s[near] - beats) <= int(round(window_s * fs))
    out[ok] = ref_c[near[ok]]
    return out


def classify(p_v: np.ndarray, p_s: np.ndarray, thr_v: float, thr_s: float) -> np.ndarray:
    """One-vs-rest decision: V if p_v >= thr_v, else S if p_s >= thr_s, else N."""
    out = np.full(len(p_v), N_CLASS, dtype=np.int64)
    out[p_s >= thr_s] = S_CLASS
    out[p_v >= thr_v] = V_CLASS
    return out


class BeatClassifier:
    """Frozen beat classifier (results/beatclass/model.json). fold=None -> final models; fold=k -> the CV fold-k
    models, used for cross-fitting (classes of a training record from the model that did not see it)."""

    def __init__(self, spec: dict, fold: int | None = None):
        import lightgbm as lgb
        if fold is None:
            files = {c: spec["models"][c]["file"] for c in ("V", "S")}
            self.thr = spec["thresholds"]
        else:
            files = spec["fold_models"][str(fold)]
            self.thr = spec["fold_thresholds"][str(fold)]
        self.mv = lgb.Booster(model_file=files["V"])
        self.ms = lgb.Booster(model_file=files["S"])

    def predict(self, sig_bp: np.ndarray, beats: np.ndarray, types, fs: float = 128.0) -> np.ndarray:
        if len(beats) == 0:
            return np.zeros(0, dtype=np.int64)
        X = beat_features(sig_bp, beats, types, fs)
        return classify(self.mv.predict(X), self.ms.predict(X), self.thr["V"], self.thr["S"])


def classifier_for(spec: dict, db: str, rec: str) -> "BeatClassifier":
    """Cross-fitted classifier for a record: its CV fold model if the beat classifier trained on it, else final."""
    f = spec["record_fold"].get(f"{db}/{rec}")
    return BeatClassifier(spec, f)


WINDOW_FEATURES = ["frac_S", "frac_V", "nn_frac", "nn_rmssd_norm", "nn_cov", "nn_pnn50", "nn_mad_drr_norm",
                   "nn_frac_big_drr", "nn_tpr"]


def window_features(beats: np.ndarray, classes: np.ndarray, starts: np.ndarray, w: int, fs: float) -> np.ndarray:
    """Per-window features from beat classes: ectopy fractions and RR irregularity of NN intervals only (both
    beats classified N), so that sinus rhythm with ectopic beats is not mistaken for AF."""
    beats = np.asarray(beats)
    X = np.full((len(starts), len(WINDOW_FEATURES)), np.nan, dtype=np.float32)
    for k, s in enumerate(starts):
        lo, hi = np.searchsorted(beats, [s, s + w])
        if hi - lo < 4:
            continue
        b, c = beats[lo:hi], classes[lo:hi]
        X[k, 0] = np.mean(c == S_CLASS)
        X[k, 1] = np.mean(c == V_CLASS)
        rr = np.diff(b) / fs
        nn = (c[1:] == N_CLASS) & (c[:-1] == N_CLASS)
        X[k, 2] = np.mean(nn)
        r = rr[nn]
        if len(r) >= 4:
            m = r.mean()
            d = np.diff(r)
            X[k, 3] = np.sqrt(np.mean(d ** 2)) / m
            X[k, 4] = r.std() / m
            X[k, 5] = np.mean(np.abs(d) > 0.05)
            X[k, 6] = np.median(np.abs(d)) / m
            X[k, 7] = np.mean(np.abs(d) / m > 0.15)
            tp = np.sum(((r[1:-1] > r[:-2]) & (r[1:-1] > r[2:])) | ((r[1:-1] < r[:-2]) & (r[1:-1] < r[2:])))
            X[k, 8] = tp / ((2 * len(r) - 4) / 3)
    return X
