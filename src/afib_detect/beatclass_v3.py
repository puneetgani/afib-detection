"""Beat-by-beat classification v3: the five AAMI classes N / S / V / F / Q for beats found by our detector.

Classes (EC57 4.2 / AAMI, src/afib_detect/ec57.py AAMI_CLASS): 0 N (N L R B e j n), 1 S (A a J S), 2 V (V E r),
3 F (F), 4 Q (/ f Q ?). On the device Q is a *reject* output: "this beat cannot be classified reliably" (noise,
artefact, false detection). Under EC57 A.3.5.2 a device q on a reference N beat is not a VEB / SVEB false positive,
while Vq / Sq count as false negatives, so rejecting trades Se for +P.

Features (all from the 128-Hz signal band-passed 0.5-40 Hz, the beat times and the detector's beat type; every
feature is a median / mean / correlation / arg-max over short segments, so it ports to an MCU without FFTs):

  v2 block (30)   exactly afib_detect.beatclass.FEATURE_NAMES (RR timing, morphology vs a local +-32-beat
                  template, P region vs that template, detector PVC / unknown flags, 8 residual samples)
  RR context (9)  rr_rec: median RR over +-256 beats (record-level, updated every 16 beats); pre / post RR relative
                  to it; local rhythm irregularity over +-8 beats *excluding the beat's own pre and post RR*
                  (CV, median |dRR| / median, fraction of |dRR| > 15 %), pre / post / compensatory pause relative to
                  that context median. Separates a premature beat in regular sinus rhythm from an early beat in AF.
  global morph (11) a dominant-beat template per 16-beat block: median of the +-256 surrounding beats (stride 2) that
                  match their local template (corr >= 0.9, amplitude 0.7-1.4); correlation, amplitude, residual,
                  width, area, slope, QRS-core energy, energy-based QRS duration and its ratio, R-peak lag, polarity
                  against it, and the correlation of the local template with it (bigeminy / AF morph drift)
  P wave (5)      the beat's P region (250-94 ms pre-R, linearly detrended) against the dominant template's P
                  region: correlation, amplitude (relative to dominant QRS), RMS ratio, P-peak lag, PR proxy
  quality (4)     +-0.5 s around the beat, outside the QRS core: high-frequency (2nd-difference) RMS, baseline
                  swing (16-sample moving mean range), largest excursion and fraction of samples above half the
                  beat's own peak (all relative to the dominant QRS amplitude / the beat's own)

Decision (classify): Q if p_Q >= t_Q, else V if p_V >= t_V, else F if p_F >= t_F, else S if p_S >= t_S, else N.
One-vs-rest binary LightGBM models (exportable with scripts/export_lgbm_c.py); thresholds tuned by nested CV in
scripts/train_beatclass_v3.py.
"""
from __future__ import annotations

import warnings

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as _swv

from . import beatclass as B2

N_CLASS, S_CLASS, V_CLASS, F_CLASS, Q_CLASS = 0, 1, 2, 3, 4
CLASS_NAMES = ["N", "S", "V", "F", "Q"]
UNMATCHED = -2                 # detection with no reference beat within 150 ms
AAMI5 = {**{c: N_CLASS for c in "NLRBejn"}, **{c: S_CLASS for c in "AaJS"}, **{c: V_CLASS for c in "VEr"},
         "F": F_CLASS, **{c: Q_CLASS for c in "/fQ?"}}
BEAT_SYMBOLS = "NLRBAaJSVrFejnE/fQ?"

QRS_A, QRS_B = B2.QRS_A, B2.QRS_B      # -94 .. +156 ms at 128 Hz
P_A, P_B = B2.P_A, B2.P_B              # 250 .. 94 ms before R
NEIGH = B2.NEIGH
BLK, GWIN = 16, 256                    # dominant template / record RR: recomputed every 16 beats over +-256 beats
CTX = 8                                # rhythm context: +-8 RR intervals around the beat
SQ = 64                                # quality window: +-0.5 s at 128 Hz
CORE_A, CORE_B = 8, 9                  # QRS core for energy: -62 .. +62 ms

V2_NAMES = list(B2.FEATURE_NAMES)
RR_NAMES = ["rr_rec", "pre_rec", "post_rec", "ctx_cv", "ctx_msd", "ctx_irr", "pre_ctx", "post_ctx", "comp_ctx"]
GM_NAMES = ["g_corr", "g_amp", "g_resid", "g_width_ratio", "g_area", "g_slope", "g_energy", "qrs_dur",
            "g_dur_ratio", "g_peak_lag", "tm_g_corr"]
P_NAMES = ["gp_corr", "p_amp_g", "p_rms_ratio", "p_lag", "pr_beat"]
SQI_NAMES = ["sqi_hf", "sqi_lf", "sqi_out_max", "sqi_out_frac"]
FEATURE_NAMES = V2_NAMES + RR_NAMES + GM_NAMES + P_NAMES + SQI_NAMES
GROUPS = {"v2": V2_NAMES, "rr_ctx": RR_NAMES, "global_morph": GM_NAMES, "p_wave": P_NAMES, "sqi": SQI_NAMES}


# ----------------------------------------------------------------------------- helpers
def _nanmed(a: np.ndarray, axis: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(a, axis=axis)


def _row_median(W: np.ndarray, full: np.ndarray) -> np.ndarray:
    """Median of each row of W ignoring NaN; rows flagged `full` (no NaN) use the fast path."""
    out = np.full(len(W), np.nan)
    if full.any():
        out[full] = np.median(W[full], axis=1)
    if (~full).any():
        out[~full] = _nanmed(W[~full], axis=1)
    return out


def _local_template(segs: np.ndarray, k: int = NEIGH, chunk: int = 2048) -> np.ndarray:
    """Per beat: median of the +-k neighbouring beats' segments, the beat itself excluded (as v2)."""
    n, m = segs.shape
    out = np.full((n, m), np.nan, dtype=np.float32)
    if n < 2:
        return out
    P = np.vstack([np.full((k, m), np.nan, np.float32), segs, np.full((k, m), np.nan, np.float32)])
    offs = np.r_[np.arange(-k, 0), np.arange(1, k + 1)] + k
    for a in range(0, n, chunk):
        i = np.arange(a, min(n, a + chunk))
        G = P[i[:, None] + offs[None, :]]
        out[i] = _nanmed(G, axis=1)
    return out


def _detrend(p: np.ndarray) -> np.ndarray:
    """Remove the straight line through the first and last samples of each row."""
    m = p.shape[1]
    w = np.linspace(0.0, 1.0, m, dtype=np.float32)[None, :]
    return p - (p[:, :1] * (1 - w) + p[:, -1:] * w)


def _energy_duration(s: np.ndarray, fs: float) -> np.ndarray:
    """Time spanning the central 80 % of the squared-derivative energy of each segment (robust QRS width)."""
    d = np.diff(s, axis=1) ** 2
    c = np.cumsum(d, axis=1)
    tot = c[:, -1:]
    with np.errstate(invalid="ignore", divide="ignore"):
        c = c / tot
    lo = np.argmax(c >= 0.1, axis=1)
    hi = np.argmax(c >= 0.9, axis=1)
    out = (hi - lo + 1).astype(np.float32) / fs
    out[~np.isfinite(tot[:, 0]) | (tot[:, 0] <= 0)] = np.nan
    return out


def _ptp(a: np.ndarray) -> np.ndarray:
    return np.nanmax(a, axis=1) - np.nanmin(a, axis=1)


# ----------------------------------------------------------------------------- v2 block (vectorised)
def v2_features(sig: np.ndarray, beats: np.ndarray, types, fs: float = 128.0):
    """afib_detect.beatclass.beat_features for all beats, vectorised (same definitions), plus the intermediate
    arrays the v3 features reuse."""
    beats = np.asarray(beats, dtype=np.int64)
    n = len(beats)
    types = np.ones(n, dtype=np.int64) if types is None else np.asarray(types)
    rr = np.diff(beats) / fs
    pre = np.r_[np.nan, rr]
    post = np.r_[rr, np.nan]
    L = B2.LOCAL_RR + 1
    Pp = np.r_[np.full(L, np.nan), pre]
    W = _swv(Pp, L)[:n]                          # row i = pre[i-9 : i]
    local = _row_median(W, np.isfinite(W).all(axis=1))
    if len(rr):
        local[np.isnan(local)] = np.nanmedian(rr)
    H = B2.LONG_RR
    longm = np.full(n, np.nan)
    if len(rr):
        Rp = np.r_[np.full(H, np.nan), rr, np.full(H, np.nan)]
        W = _swv(Rp, 2 * H)[:n]                  # row i = rr[i-64 : i+64]
        longm = _row_median(W, np.isfinite(W).all(axis=1))
    segs = B2._segments(sig, beats, QRS_A, QRS_B)
    psegs = B2._segments(sig, beats, P_A, -P_B)
    tm = _local_template(segs)
    pt = _local_template(psegs)
    X = np.full((n, len(V2_NAMES)), np.nan, dtype=np.float32)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        p, q, l, Lm = pre, post, local, longm
        X[:, 0:10] = np.c_[p, q, l, Lm, p / l, q / l, p / q, p / Lm, q / Lm, (q - p) / Lm]
        tptp = _ptp(tm)
        sptp = _ptp(segs)
        X[:, 10] = B2._corr(segs, tm)
        X[:, 11] = sptp / tptp
        X[:, 12] = np.sqrt(np.nanmean((segs - tm) ** 2, axis=1)) / tptp
        ws, wt = B2._width(segs), B2._width(tm)
        X[:, 13] = ws / fs
        X[:, 14] = ws / wt
        X[:, 15] = np.nansum(np.abs(segs), axis=1) / np.nansum(np.abs(tm), axis=1)
        X[:, 16] = np.sign(segs[:, QRS_A]) * np.sign(tm[:, QRS_A])
        X[:, 17] = (np.nanmax(np.abs(np.diff(segs, axis=1)), axis=1)
                    / np.nanmax(np.abs(np.diff(tm, axis=1)), axis=1))
        X[:, 18] = B2._corr(psegs, pt)
        X[:, 19] = _ptp(psegs) / _ptp(pt)
        X[:, 20] = (types == 5).astype(np.float32)
        X[:, 21] = (types == 13).astype(np.float32)
        X[:, 22:30] = ((segs - tm) / tptp[:, None])[:, ::4]
    X[~np.isfinite(X)] = np.nan
    return X, dict(rr=rr, pre=pre, post=post, segs=segs, psegs=psegs, tm=tm)


# ----------------------------------------------------------------------------- v3 features
def _dominant(segs, psegs, rr, ok, n):
    """Per-16-beat-block dominant QRS / P templates and record RR (medians over +-256 beats)."""
    nb = (n + BLK - 1) // BLK
    gq = np.full((nb, segs.shape[1]), np.nan, np.float32)
    gp = np.full((nb, psegs.shape[1]), np.nan, np.float32)
    rrec = np.full(nb, np.nan)
    fin = np.isfinite(segs).all(axis=1)
    for b in range(nb):
        a, e = max(0, b * BLK - GWIN), min(n, b * BLK + BLK + GWIN)
        w = np.arange(a, e, 2)
        sel = w[ok[w] & fin[w]]
        if len(sel) < 8:
            sel = w[fin[w]]
        if len(sel):
            gq[b] = np.median(segs[sel], axis=0)
            gp[b] = _nanmed(psegs[sel], axis=0)
        r = rr[a:max(a, e - 1)]
        r = r[np.isfinite(r)]
        if len(r):
            rrec[b] = np.median(r)
    blk = np.arange(n) // BLK
    return gq[blk], gp[blk], rrec[blk]


def beat_features(sig: np.ndarray, beats: np.ndarray, types=None, fs: float = 128.0) -> np.ndarray:
    """Feature matrix (len(beats) x len(FEATURE_NAMES)) for every beat. NaN where a feature is undefined (record
    edges, single beats); LightGBM handles NaN natively."""
    sig = np.asarray(sig, dtype=np.float32)
    beats = np.asarray(beats, dtype=np.int64)
    n = len(beats)
    X = np.full((n, len(FEATURE_NAMES)), np.nan, dtype=np.float32)
    if n == 0:
        return X
    X2, A = v2_features(sig, beats, types, fs)
    X[:, :len(V2_NAMES)] = X2
    rr, pre, post, segs, psegs, tm = A["rr"], A["pre"], A["post"], A["segs"], A["psegs"], A["tm"]
    c0 = len(V2_NAMES)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        # --- RR context
        ok = (X2[:, 10] >= 0.9) & (X2[:, 11] >= 0.7) & (X2[:, 11] <= 1.4)
        gq, gpt, rrec = _dominant(segs, psegs, rr, ok, n)
        Rp = np.r_[np.full(CTX + 1, np.nan), rr, np.full(CTX + 1, np.nan)]
        Wv = _swv(Rp, CTX)
        before = Wv[0:n]                         # rr[i-9 : i-1]  (excludes pre = rr[i-1])
        after = Wv[CTX + 2:CTX + 2 + n]          # rr[i+1 : i+9]  (excludes post = rr[i])
        ctx = np.hstack([before, after])
        cmed = _nanmed(ctx, axis=1)
        cmean = np.nanmean(ctx, axis=1)
        d = np.abs(np.hstack([np.diff(before, axis=1), np.diff(after, axis=1)]))
        X[:, c0 + 0] = rrec
        X[:, c0 + 1] = pre / rrec
        X[:, c0 + 2] = post / rrec
        X[:, c0 + 3] = np.nanstd(ctx, axis=1) / cmean
        X[:, c0 + 4] = _nanmed(d, axis=1) / cmed
        X[:, c0 + 5] = np.nanmean(np.where(np.isfinite(d), (d / cmean[:, None]) > 0.15, np.nan), axis=1)
        X[:, c0 + 6] = pre / cmed
        X[:, c0 + 7] = post / cmed
        X[:, c0 + 8] = (pre + post) / (2 * cmed)
        # --- morphology vs the dominant template
        c1 = c0 + len(RR_NAMES)
        gptp = _ptp(gq)
        sptp = _ptp(segs)
        X[:, c1 + 0] = B2._corr(segs, gq)
        X[:, c1 + 1] = sptp / gptp
        X[:, c1 + 2] = np.sqrt(np.nanmean((segs - gq) ** 2, axis=1)) / gptp
        X[:, c1 + 3] = B2._width(segs) / B2._width(gq)
        X[:, c1 + 4] = np.nansum(np.abs(segs), axis=1) / np.nansum(np.abs(gq), axis=1)
        X[:, c1 + 5] = (np.nanmax(np.abs(np.diff(segs, axis=1)), axis=1)
                        / np.nanmax(np.abs(np.diff(gq, axis=1)), axis=1))
        cs, ce = QRS_A - CORE_A, QRS_A + CORE_B
        X[:, c1 + 6] = np.sum(segs[:, cs:ce] ** 2, axis=1) / np.sum(gq[:, cs:ce] ** 2, axis=1)
        db, dg = _energy_duration(segs, fs), _energy_duration(gq, fs)
        X[:, c1 + 7] = db
        X[:, c1 + 8] = db / dg
        fin = np.isfinite(segs).all(axis=1) & np.isfinite(gq).all(axis=1)
        lag = np.full(n, np.nan, np.float32)
        lag[fin] = (np.argmax(np.abs(segs[fin]), axis=1) - np.argmax(np.abs(gq[fin]), axis=1)) / fs
        X[:, c1 + 9] = lag
        X[:, c1 + 10] = B2._corr(tm, gq)
        # --- P wave vs the dominant template's P region
        c2 = c1 + len(GM_NAMES)
        pd_, gd = _detrend(psegs), _detrend(gpt)
        X[:, c2 + 0] = B2._corr(pd_, gd)
        X[:, c2 + 1] = _ptp(pd_) / gptp
        X[:, c2 + 2] = np.sqrt(np.nanmean(pd_ ** 2, axis=1)) / np.sqrt(np.nanmean(gd ** 2, axis=1))
        fp = np.isfinite(pd_).all(axis=1) & np.isfinite(gd).all(axis=1)
        pk_b = np.full(n, np.nan)
        pk_g = np.full(n, np.nan)
        pk_b[fp] = np.argmax(np.abs(pd_[fp]), axis=1)
        pk_g[fp] = np.argmax(np.abs(gd[fp]), axis=1)
        X[:, c2 + 3] = (pk_b - pk_g) / fs
        X[:, c2 + 4] = (P_A - pk_b) / fs
        # --- signal quality around the beat (outside the QRS core)
        c3 = c2 + len(P_NAMES)
        w = B2._segments(sig, beats, SQ, SQ)
        out_mask = np.ones(2 * SQ, bool)
        out_mask[SQ - QRS_A:SQ + QRS_B] = False
        d2 = np.abs(np.diff(w, n=2, axis=1))
        m2 = out_mask[1:-1]
        X[:, c3 + 0] = np.sqrt(np.mean(d2[:, m2] ** 2, axis=1)) / gptp
        mm = _swv(w, 16, axis=1).mean(axis=2)
        X[:, c3 + 1] = _ptp(mm) / gptp
        wo = np.abs(w[:, out_mask])
        X[:, c3 + 2] = np.max(wo, axis=1) / gptp
        half = 0.5 * np.nanmax(np.abs(segs), axis=1)
        X[:, c3 + 3] = np.mean(wo > half[:, None], axis=1)
        X[~np.isfinite(w).all(axis=1), c3:c3 + 4] = np.nan
    X[~np.isfinite(X)] = np.nan
    return X


# ----------------------------------------------------------------------------- labels
def reference_labels(db: str, rec: str, root, fs: float = 128.0) -> tuple[np.ndarray, np.ndarray]:
    """Reference beat times (at fs) and 5-class AAMI labels (0..4) from the record's .atr."""
    import wfdb
    base = str(root / db / rec)
    a = wfdb.rdann(base, "atr")
    fs0 = float(wfdb.rdheader(base).fs)
    sym = np.array(a.symbol)
    is_beat = np.isin(sym, list(BEAT_SYMBOLS))
    cls = np.array([AAMI5.get(s, Q_CLASS) for s in sym[is_beat]], dtype=np.int64)
    return np.round(a.sample[is_beat] * fs / fs0).astype(np.int64), cls


match_labels = B2.match_labels     # nearest reference beat within 150 ms, -2 if none


# ----------------------------------------------------------------------------- decision
def classify(p_v, p_s, p_f, p_q, thr: dict) -> np.ndarray:
    """Q if p_Q >= t_Q (reject), else V if p_V >= t_V, else F if p_F >= t_F, else S if p_S >= t_S, else N.
    A threshold > 1 (or a missing model, p = 0) disables that class."""
    p_v = np.asarray(p_v)
    out = np.full(len(p_v), N_CLASS, dtype=np.int64)
    out[np.asarray(p_s) >= thr["S"]] = S_CLASS
    out[np.asarray(p_f) >= thr["F"]] = F_CLASS
    out[p_v >= thr["V"]] = V_CLASS
    out[np.asarray(p_q) >= thr["Q"]] = Q_CLASS
    return out


class BeatClassifierV3:
    """Frozen v3 classifier (results/beatclass_v3/model.json). fold=None -> final models; fold=k -> the CV fold-k
    models (cross-fitting: classes of a training record from the model that did not see it)."""

    MODELS = ("V", "S", "F", "Q")

    def __init__(self, spec: dict, fold: int | None = None, reject: bool = True):
        import lightgbm as lgb
        if fold is None:
            files = {c: spec["models"][c]["file"] for c in self.MODELS if c in spec["models"]}
            thr = dict(spec["thresholds"])
        else:
            files = spec["fold_models"][str(fold)]
            thr = dict(spec["fold_thresholds"][str(fold)])
        if not reject:
            thr["Q"] = 2.0
        self.thr = thr
        self.m = {c: lgb.Booster(model_file=f) for c, f in files.items()}

    def predict_proba(self, X: np.ndarray) -> dict:
        return {c: (self.m[c].predict(X) if c in self.m else np.zeros(len(X))) for c in self.MODELS}

    def predict(self, sig_bp: np.ndarray, beats: np.ndarray, types, fs: float = 128.0) -> np.ndarray:
        if len(beats) == 0:
            return np.zeros(0, dtype=np.int64)
        p = self.predict_proba(beat_features(sig_bp, beats, types, fs))
        return classify(p["V"], p["S"], p["F"], p["Q"], self.thr)


def classifier_for(spec: dict, db: str, rec: str, reject: bool = True) -> BeatClassifierV3:
    """Cross-fitted classifier for a record: its CV fold model if v3 trained on it, else the final model."""
    return BeatClassifierV3(spec, spec["record_fold"].get(f"{db}/{rec}"), reject)


# ----------------------------------------------------------------------------- AF-window features
WINDOW_FEATURES = B2.WINDOW_FEATURES + ["frac_F", "frac_Q"]


def window_features(beats: np.ndarray, classes: np.ndarray, starts: np.ndarray, w: int, fs: float) -> np.ndarray:
    """v2 window features (same columns and order; NN intervals = both beats classified N, so S / V / F / Q beats
    and rejected beats never enter the irregularity measures) plus the fractions of F and Q beats."""
    classes = np.asarray(classes)
    X = np.full((len(starts), len(WINDOW_FEATURES)), np.nan, dtype=np.float32)
    X[:, :len(B2.WINDOW_FEATURES)] = B2.window_features(beats, classes, starts, w, fs)
    beats = np.asarray(beats)
    for k, s in enumerate(starts):
        lo, hi = np.searchsorted(beats, [s, s + w])
        if hi - lo < 4:
            continue
        c = classes[lo:hi]
        X[k, -2] = np.mean(c == F_CLASS)
        X[k, -1] = np.mean(c == Q_CLASS)
    return X
