"""Train beat classifier v3 (AAMI N / S / V / F / Q) on svdb + incartdb + ltafdb (+ ltdb when its download is
complete and its SHA-256 sums verify). MIT-BIH, NST, EDB and CPSC2021 are never read here; the only NSTDB files
read are the noise-only records ma and bw (never em, never the 118e* / 119e* test records).

Stages
  features   per training record and condition (clean; + 'ma' and + 'bw' NSTDB noise at an SNR of 18 / 12 / 6 /
             0 dB chosen per record by hash): run our C beat detector on the (noisy) signal, match detections to
             the reference labels (150 ms; -2 = false detection), compute afib_detect.beatclass_v3.beat_features
             for EVERY beat. Saved: all beats (evaluation) + a training subset (all S / V / F / Q, false detections
             up to U_CAP, N up to N_CAP) with weights that undo the sub-sampling. data/cache/beatclass_v3/.
  ablation   which feature groups help: patient-grouped 5-fold CV of V and S models per feature set, nested
             thresholds, statistics on the weighted training subsets (unbiased for all-beat counts).
  train      the chosen feature set: patient-grouped 5-fold CV (v2's exact fold assignment; ltdb added per
             subject), one-vs-rest LightGBM V, S, F, Q models per fold (fold models kept for cross-fitting),
             out-of-fold probabilities for ALL beats of the held-out records (clean and noisy), nested thresholds
             (fold f scored with thresholds tuned on the other folds' out-of-fold predictions), v2's fold models
             scored on the same beats, Q reject trade-off, final models on all records -> models/beatclass_v3/,
             results/beatclass_v3/model.json.

Statistics follow EC57 A.3.5.2 accounting on our detector's beats: V +P = Vv / (Nv + Sv + Ov) (Fv, Qv in
neither), S +P = Ss / (Ns + Vs + Fs + Os), a q on any beat is never a false positive, Vq / Sq are false
negatives, and Se counts reference beats the detector missed as false negatives.

Usage: PYTHONPATH=src:scripts .venv/bin/python scripts/train_beatclass_v3.py --stage all --workers 4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import wfdb

from afib_detect import beatclass as B2
from afib_detect import beatclass_v3 as B3
from afib_detect import data as D
from afib_detect.beatdet import build, cached_ptd, ptd_detect
from afib_detect.data import resample
from afib_detect.experiment import _jsonable
from afib_detect.pipeline import load_config, noisy_signal
from afib_detect.qrs import bandpass

BASE_DBS = ("svdb", "incartdb", "ltafdb")
FORBIDDEN = ("mitdb", "nstdb", "edb", "cpsc2021")      # test / hold-out sets: never listed or loaded here
CONDS = ("clean", "ma", "bw")
SNRS = (18, 12, 6, 0)
N_CAP = {"clean": 4000, "ma": 1500, "bw": 1500}
U_CAP = 4000
SUBDIR = "beatclass_v3"
OUT = Path("results/beatclass_v3")
MOD = Path("models/beatclass_v3")
V2_SPEC = Path("results/beatclass/model.json")
THREADS = 4
MODELS = ("V", "S", "F", "Q")
log = logging.getLogger("beatclass_v3")


# ----------------------------------------------------------------------------- data
def verify_ltdb(root: Path) -> tuple[bool, str]:
    """ltdb is used only if every record's .hea/.dat/.atr is listed in data/ltdb.SHA256SUMS.txt and matches."""
    sums_f, rec_f = root / "ltdb.SHA256SUMS.txt", root / "ltdb" / "RECORDS"
    if not sums_f.exists() or not rec_f.exists():
        return False, "ltdb RECORDS or SHA256SUMS missing"
    sums = {}
    for line in sums_f.read_text().splitlines():
        if line.strip():
            h, name = line.split(maxsplit=1)
            sums[name.strip()] = h
    for r in D.list_records("ltdb", root):
        for ext in ("hea", "dat", "atr"):
            if f"{r}.{ext}" not in sums:
                return False, f"ltdb {r}.{ext} not in SHA256SUMS (download incomplete)"
    for name, h in sums.items():
        p = root / "ltdb" / name
        if not p.exists():
            return False, f"ltdb {name} missing"
        if hashlib.sha256(p.read_bytes()).hexdigest() != h:
            return False, f"ltdb {name} checksum mismatch"
    return True, f"ltdb verified ({len(sums)} files)"


def train_dbs(root: Path) -> tuple[tuple[str, ...], str]:
    ok, msg = verify_ltdb(root)
    return (BASE_DBS + ("ltdb",) if ok else BASE_DBS), msg


def records(root, dbs):
    assert not set(dbs) & set(FORBIDDEN)
    return [(db, r) for db in dbs for r in D.list_records(db, root)]


def _h(*parts) -> int:
    return int.from_bytes(hashlib.sha256("/".join(map(str, parts)).encode()).digest()[:4], "little")


def cond_snr(db, rec, cond):
    return None if cond == "clean" else SNRS[_h(db, rec, cond) % len(SNRS)]


_NOISE = {}


def load_noise_mabw(root: Path, fs: float) -> dict:
    """NSTDB noise-only records ma (muscle) and bw (baseline wander). em is deliberately never read."""
    if not _NOISE:
        for t in ("ma", "bw"):
            sig, f = wfdb.rdsamp(str(root / "nstdb" / t), channels=[0])
            _NOISE[t] = resample(np.nan_to_num(sig[:, 0]), f["fs"], fs)
    return _NOISE


def _paths(root, cond, db, rec):
    d = root / "cache" / SUBDIR / cond
    return d / f"{db}_{rec}_all.npz", d / f"{db}_{rec}_sub.npz"


def worker(args):
    cfg, db, rec, cond = args
    assert db not in FORBIDDEN
    root = D.data_root(cfg["data_dir"])
    fs = cfg["fs"]
    r = D.load_record(db, rec, root, fs)
    snr = cond_snr(db, rec, cond)
    if cond == "clean":
        x = r.signal
        beats, types = cached_ptd(f"{db}_{rec}", x, fs, root)
    else:
        x = noisy_signal(r.signal, load_noise_mabw(root, fs), db, rec, cond, snr, fs)
        beats, types = ptd_detect(x, fs)
    X = B3.beat_features(bandpass(x, fs), beats, types, fs)
    ref_s, ref_c = B3.reference_labels(db, rec, root, fs)
    y = B3.match_labels(beats, ref_s, ref_c, fs)
    # reference beats with no detection within 150 ms (detector misses; false negatives for every class)
    if len(beats):
        pos = np.clip(np.searchsorted(beats, ref_s), 1, max(1, len(beats) - 1))
        near = np.minimum(np.abs(beats[np.minimum(pos, len(beats) - 1)] - ref_s), np.abs(beats[pos - 1] - ref_s))
        missed = near > int(round(0.15 * fs))
    else:
        missed = np.ones(len(ref_s), bool)
    n_missed = np.bincount(ref_c[missed], minlength=5)
    rng = np.random.default_rng(_h(db, rec, cond, "sub"))
    keep, w = [], []
    for cls, cap in ((B3.N_CLASS, N_CAP[cond]), (B3.UNMATCHED, U_CAP)):
        idx = np.flatnonzero(y == cls)
        k = rng.choice(idx, min(cap, len(idx)), replace=False) if len(idx) else idx
        keep.append(k); w.append(np.full(len(k), len(idx) / max(1, len(k))))
    other = np.flatnonzero((y >= 1) & (y <= 4))
    keep.append(other); w.append(np.ones(len(other)))
    keep, w = np.concatenate(keep), np.concatenate(w)
    o = np.argsort(keep)
    keep, w = keep[o], w[o]
    fa, fsub = _paths(root, cond, db, rec)
    fa.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(subject=D.subject_id(db, rec), db=db, rec=rec, cond=cond, snr=-99 if snr is None else snr,
                n_missed=n_missed)
    np.savez(fa, X=X, y=y.astype(np.int8), **meta)
    np.savez(fsub, X=X[keep], y=y[keep].astype(np.int8), w=w.astype(np.float32), **meta)
    return db, rec, cond, len(beats)


WORKER_PEAK_GB = 1.6     # measured 1.29 GB peak RSS for one 24 h ltafdb record (bw), plus headroom


def safe_workers(requested: int, reserve_gb: float = 2.0) -> int:
    """Cap pool size by RAM that is free now, so long records cannot push a 16 GB laptop into jetsam/freeze."""
    import psutil
    avail = psutil.virtual_memory().available / 2**30
    return max(1, min(requested, int((avail - reserve_gb) // WORKER_PEAK_GB)))


def features(cfg, root, dbs, workers):
    jobs = [(cfg, db, r, c) for c in CONDS for db, r in records(root, dbs)
            if not all(p.exists() for p in _paths(root, c, db, r))]
    jobs.sort(key=lambda j: j[1] not in ("ltafdb", "ltdb"))      # long records first
    n = safe_workers(workers)
    if n < workers:
        log.warning("only enough free RAM for %d of %d requested workers; using %d", n, workers, n)
    workers = n
    log.info("beat features for %d record-conditions", len(jobs))
    with ProcessPoolExecutor(workers) as ex:
        for db, rec, c, n in ex.map(worker, jobs):
            log.info("done %s %s/%s (%d beats)", c, db, rec, n)


def _meta(z):
    return dict(subject=str(z["subject"]), db=str(z["db"]), rec=str(z["rec"]), cond=str(z["cond"]),
                snr=int(z["snr"]), n_missed=z["n_missed"])


def load_sub(root, dbs):
    out = []
    for c in CONDS:
        for db, r in records(root, dbs):
            z = np.load(_paths(root, c, db, r)[1])
            out.append(dict(X=z["X"], y=z["y"].astype(np.int64), w=z["w"], **_meta(z)))
    return out


def folds_by_subject(subjects_by_db: dict, k: int, seed: int) -> dict:
    """v2's assignment (scripts/train_beatclass.py folds_by_subject): one rng, databases in order, subjects
    permuted and dealt round-robin. With ltdb appended last, svdb / incartdb / ltafdb get v2's folds exactly."""
    rng = np.random.default_rng(seed)
    out = {}
    for db, subs in subjects_by_db.items():
        for j, s in enumerate(rng.permutation(sorted(subs))):
            out[s] = j % k
    return out


def assign_folds(cfg, root, dbs):
    subs = {db: {D.subject_id(db, r) for r in D.list_records(db, root)} for db in dbs}
    fold_of = folds_by_subject(subs, cfg["cv_folds"], cfg["seed"])
    rf = {f"{db}/{r}": fold_of[D.subject_id(db, r)] for db, r in records(root, dbs)}
    v2 = json.loads(V2_SPEC.read_text())["record_fold"]
    bad = [k for k, f in v2.items() if rf.get(k) != f]
    assert not bad, f"fold assignment differs from v2 for {bad[:5]}"
    return rf


# ----------------------------------------------------------------------------- models / statistics
def make_model(cfg, threads=THREADS):
    import lightgbm as lgb
    return lgb.LGBMClassifier(random_state=cfg["seed"], verbose=-1, n_jobs=threads, **cfg["lgbm"])


def target(y, c):
    if c == "Q":
        return ((y == B3.Q_CLASS) | (y == B3.UNMATCHED)).astype(int)
    return (y == {"V": B3.V_CLASS, "S": B3.S_CLASS, "F": B3.F_CLASS}[c]).astype(int)


ROWS = [B3.N_CLASS, B3.S_CLASS, B3.V_CLASS, B3.F_CLASS, B3.Q_CLASS, B3.UNMATCHED]   # N S V F Q O


def confusion(y, yh, w=None):
    """6 x 5 matrix: reference N S V F Q O(false detection) x device n s v f q (weighted counts)."""
    w = np.ones(len(y)) if w is None else w
    ri = np.full(len(y), -1, dtype=np.int64)
    for i, c in enumerate(ROWS):
        ri[y == c] = i
    ok = ri >= 0
    return np.bincount(ri[ok] * 5 + np.asarray(yh)[ok].astype(np.int64), weights=w[ok], minlength=30).reshape(6, 5)


def ec57_stats(m, missed=None):
    """Per-class Se / +P with EC57 A.3.5.2 accounting; missed = reference beats per class with no detection."""
    missed = np.zeros(5) if missed is None else np.asarray(missed, float)
    N, S, V, F, Q, O = range(6)
    n, s, v, f, q = range(5)
    r = lambda a, b: float(a / b) if b > 0 else float("nan")
    out = {}
    fp_cols = {"N": (n, [S, V, F, O]), "S": (s, [N, V, F, O]), "V": (v, [N, S, O]), "F": (f, [N, S, V, O])}
    for name, row in (("N", N), ("S", S), ("V", V), ("F", F)):
        col, fp_rows = fp_cols[name]
        tp = m[row, col]
        fn = m[row].sum() - tp + missed[row]
        fp = m[fp_rows, col].sum()
        out[name] = dict(se=r(tp, tp + fn), ppv=r(tp, tp + fp), tp=float(tp), fn=float(fn), fp=float(fp),
                         q_rate=r(m[row, q], m[row].sum()))
    out["Q"] = dict(rejected=float(m[:, q].sum()), rejected_frac=r(m[:, q].sum(), m.sum()),
                    false_det_rejected=r(m[O, q], m[O].sum()), ref_Q_beats=float(m[Q].sum()))
    out["n_beats"] = float(m.sum())
    return out


GRID = np.round(np.linspace(0.02, 0.98, 49), 2)


def _cum(p, w):
    """Weighted count of p >= GRID[k] for every k."""
    h, _ = np.histogram(p, bins=np.r_[GRID, 1.01], weights=w)
    below = np.histogram(p, bins=[-0.01, GRID[0]], weights=w)[0][0]
    return np.cumsum(h[::-1])[::-1], below


def best_thr(y, p, w, c, missed=0.0):
    """Threshold maximising F1 for class c under EC57 accounting (negatives exclude the classes EC57 ignores)."""
    pos = target(y, c).astype(bool)
    neg = {"V": np.isin(y, [B3.N_CLASS, B3.S_CLASS, B3.UNMATCHED]),
           "S": np.isin(y, [B3.N_CLASS, B3.V_CLASS, B3.F_CLASS, B3.UNMATCHED]),
           "F": np.isin(y, [B3.N_CLASS, B3.S_CLASS, B3.V_CLASS, B3.UNMATCHED])}[c]
    tp, _ = _cum(p[pos], w[pos])
    fp, _ = _cum(p[neg], w[neg])
    fn = w[pos].sum() - tp + missed
    f1 = 2 * tp / np.maximum(1e-9, 2 * tp + fp + fn)
    return float(GRID[int(np.argmax(f1))]), float(np.max(f1))


Q_GRID = [2.0] + [float(t) for t in np.round(np.arange(0.95, 0.04, -0.05), 2)]


def _f1(st, c):
    se, ppv = st[c]["se"], st[c]["ppv"]
    return 0.0 if not (se + ppv > 0) else 2 * se * ppv / (se + ppv)


def q_objective(st):
    """Q operating point objective: mean of VEB and SVEB F1 (EC57 accounting)."""
    return 0.5 * (_f1(st, "V") + _f1(st, "S"))


def tune(y, P, w, missed, use_f=True, use_q=True):
    """Nested-CV threshold tuning on pooled out-of-fold predictions. P: dict class -> probabilities."""
    thr = {c: best_thr(y, P[c], w, c, missed[{"V": 2, "S": 1, "F": 3}[c]])[0] for c in ("V", "S", "F")}
    if not use_f:
        thr["F"] = 2.0
    thr["Q"] = 2.0
    curve = []
    if use_q:
        best = (-1, 2.0)
        for tq in Q_GRID:
            st = ec57_stats(confusion(y, B3.classify(P["V"], P["S"], P["F"], P["Q"], {**thr, "Q": tq}), w), missed)
            obj = q_objective(st)
            curve.append(dict(t_Q=tq, objective=obj, V_se=st["V"]["se"], V_ppv=st["V"]["ppv"], S_se=st["S"]["se"],
                              S_ppv=st["S"]["ppv"], N_q_rate=st["N"]["q_rate"], rejected_frac=st["Q"]["rejected_frac"]))
            if obj > best[0] + 1e-4:
                best = (obj, tq)
        thr["Q"] = best[1]
    return thr, curve


# ----------------------------------------------------------------------------- ablation (weighted subsets)
def ablation(cfg, root, dbs, rf):
    recs = load_sub(root, dbs)
    for r in recs:
        r["fold"] = rf[f"{r['db']}/{r['rec']}"]
    names = B3.FEATURE_NAMES
    gi = lambda *gs: [names.index(f) for g in gs for f in B3.GROUPS[g]]
    configs = {
        "v2_feat_clean_train": (gi("v2"), ("clean",)),
        "v2_feat_noisy_train": (gi("v2"), CONDS),
        "+rr_ctx": (gi("v2", "rr_ctx"), CONDS),
        "+rr_ctx+global_morph": (gi("v2", "rr_ctx", "global_morph"), CONDS),
        "+rr_ctx+global_morph+p_wave": (gi("v2", "rr_ctx", "global_morph", "p_wave"), CONDS),
        "all (+sqi)": (gi("v2", "rr_ctx", "global_morph", "p_wave", "sqi"), CONDS),
    }
    k = cfg["cv_folds"]
    cat = lambda rs, key: np.concatenate([r[key] for r in rs])
    res = {}
    for name, (cols, tconds) in configs.items():
        for f in range(k):
            tr = [r for r in recs if r["fold"] != f and r["cond"] in tconds]
            X, y = cat(tr, "X")[:, cols], cat(tr, "y")
            ms = {c: make_model(cfg).fit(X, target(y, c)) for c in ("V", "S")}
            for r in recs:
                if r["fold"] == f:
                    r["p"] = {c: ms[c].predict_proba(r["X"][:, cols])[:, 1] for c in ("V", "S")}
        out = {}
        yh = {}
        for f in range(k):
            o = [r for r in recs if r["fold"] != f]
            yo, wo = cat(o, "y"), cat(o, "w")
            thr = {c: best_thr(yo, np.concatenate([r["p"][c] for r in o]), wo, c)[0] for c in ("V", "S")}
            for r in recs:
                if r["fold"] == f:
                    z = np.zeros(len(r["y"]))
                    yh[id(r)] = B3.classify(r["p"]["V"], r["p"]["S"], z, z, {**thr, "F": 2.0, "Q": 2.0})
        for grp, sel in (("clean", lambda r: r["cond"] == "clean"), ("noisy", lambda r: r["cond"] != "clean")):
            rs = [r for r in recs if sel(r)]
            m = sum(confusion(r["y"], yh[id(r)], r["w"]) for r in rs)
            st = ec57_stats(m, sum(r["n_missed"] for r in rs))
            out[grp] = {c: dict(se=st[c]["se"], ppv=st[c]["ppv"]) for c in ("N", "S", "V")}
            for db in dbs:
                rd = [r for r in rs if r["db"] == db]
                std = ec57_stats(sum(confusion(r["y"], yh[id(r)], r["w"]) for r in rd), sum(r["n_missed"] for r in rd))
                out[grp][db] = {c: dict(se=std[c]["se"], ppv=std[c]["ppv"]) for c in ("S", "V")}
        res[name] = dict(n_features=len(cols), train_conditions=list(tconds), **out)
        log.info("ablation %-30s clean V %.3f/%.3f S %.3f/%.3f | noisy V %.3f/%.3f S %.3f/%.3f", name,
                 out["clean"]["V"]["se"], out["clean"]["V"]["ppv"], out["clean"]["S"]["se"], out["clean"]["S"]["ppv"],
                 out["noisy"]["V"]["se"], out["noisy"]["V"]["ppv"], out["noisy"]["S"]["se"], out["noisy"]["S"]["ppv"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ablation.json").write_text(json.dumps(_jsonable(res), indent=1))
    return res


# ----------------------------------------------------------------------------- full nested CV + final models
def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _tables(entries, yh_key, dbs):
    """entries: list of dicts with y, n_missed, db, cond and predictions[yh_key]. Clean / noisy x DB tables."""
    out = {}
    for grp, sel in (("clean", lambda e: e["cond"] == "clean"), ("noisy", lambda e: e["cond"] != "clean"),
                     ("noisy_ma", lambda e: e["cond"] == "ma"), ("noisy_bw", lambda e: e["cond"] == "bw")):
        es = [e for e in entries if sel(e)]
        t = {}
        for db in ("all",) + tuple(dbs):
            ed = es if db == "all" else [e for e in es if e["db"] == db]
            if not ed:
                continue
            m = sum(confusion(e["y"], e[yh_key]) for e in ed)
            t[db] = ec57_stats(m, sum(e["n_missed"] for e in ed))
            t[db]["matrix_rows_NSVFQO_cols_nsvfq"] = m.astype(int).tolist()
        if grp.startswith("noisy"):
            for snr in SNRS:
                ed = [e for e in es if e["snr"] == snr]
                if ed:
                    t[f"snr{snr}"] = ec57_stats(sum(confusion(e["y"], e[yh_key]) for e in ed),
                                                sum(e["n_missed"] for e in ed))
        out[grp] = t
    return out


def train(cfg, root, dbs, rf, ltdb_msg, use_f=None):
    import lightgbm as lgb
    recs = load_sub(root, dbs)
    for r in recs:
        r["fold"] = rf[f"{r['db']}/{r['rec']}"]
    k = cfg["cv_folds"]
    cat = lambda rs, key: np.concatenate([r[key] for r in rs])
    v2 = json.loads(V2_SPEC.read_text())
    (MOD / "folds").mkdir(parents=True, exist_ok=True)
    fold_files = {}
    entries = []                                   # all beats of every record-condition, out-of-fold
    for f in range(k):
        tr = [r for r in recs if r["fold"] != f]
        X, y = cat(tr, "X"), cat(tr, "y")
        files = {}
        for c in MODELS:
            m = make_model(cfg).fit(X, target(y, c))
            p = MOD / "folds" / f"BC3_{c}_fold{f}.txt"
            m.booster_.save_model(str(p))
            files[c] = str(p)
        fold_files[str(f)] = files
        b3 = {c: lgb.Booster(model_file=fp) for c, fp in files.items()}
        b2 = {c: lgb.Booster(model_file=v2["fold_models"][str(f)][c]) for c in ("V", "S")}
        for cond in CONDS:
            for db, rec in records(root, dbs):
                if rf[f"{db}/{rec}"] != f:
                    continue
                z = np.load(_paths(root, cond, db, rec)[0])
                Xa = z["X"]
                e = dict(y=z["y"], **_meta(z), fold=f)
                if len(Xa):
                    e["p"] = {c: b3[c].predict(Xa, num_threads=THREADS).astype(np.float32) for c in MODELS}
                    e["p2"] = {c: b2[c].predict(Xa[:, :len(B3.V2_NAMES)], num_threads=THREADS).astype(np.float32)
                               for c in ("V", "S")}
                else:
                    e["p"] = {c: np.zeros(0, np.float32) for c in MODELS}
                    e["p2"] = {c: np.zeros(0, np.float32) for c in ("V", "S")}
                entries.append(e)
        log.info("fold %d: models trained, %d held-out record-conditions predicted", f,
                 sum(e["fold"] == f for e in entries))
    pool = lambda es, key, c: np.concatenate([e[key][c] for e in es])
    Pfn = lambda es, key: {c: pool(es, key, c) for c in (MODELS if key == "p" else ("V", "S"))}

    def tune_pool(es, key, use_f_, use_q_):
        y = np.concatenate([e["y"] for e in es])
        P = Pfn(es, key)
        if key == "p2":
            P = {**P, "F": np.zeros(len(y)), "Q": np.zeros(len(y))}
        return tune(y, P, np.ones(len(y)), sum(e["n_missed"] for e in es), use_f_, use_q_)

    # F: decide on nested CV whether its out-of-fold F1 is credible (F enabled in decision only if so)
    fold_thr, fold_thr_noq, fold_thr_v2re, q_curves = {}, {}, {}, {}
    for f in range(k):
        other = [e for e in entries if e["fold"] != f]
        fold_thr[str(f)], q_curves[str(f)] = tune_pool(other, "p", True, True)
        fold_thr_v2re[str(f)], _ = tune_pool(other, "p2", False, False)
    for e in entries:
        t = fold_thr[str(e["fold"])]
        p = e["p"]
        e["yh_v3_f"] = B3.classify(p["V"], p["S"], p["F"], p["Q"], t).astype(np.int8)
        t2 = v2["fold_thresholds"][str(e["fold"])]
        z = np.zeros(len(e["y"]))
        e["yh_v2"] = B3.classify(e["p2"]["V"], e["p2"]["S"], z, z, dict(V=t2["V"], S=t2["S"], F=2.0, Q=2.0)).astype(np.int8)
        tr = fold_thr_v2re[str(e["fold"])]
        e["yh_v2re"] = B3.classify(e["p2"]["V"], e["p2"]["S"], z, z, {**tr, "F": 2.0, "Q": 2.0}).astype(np.int8)
    t_f = _tables(entries, "yh_v3_f", dbs)
    f_stats = t_f["clean"]["all"]["F"]
    f_f1 = 0.0 if not (f_stats["se"] + f_stats["ppv"] > 0) else 2 * f_stats["se"] * f_stats["ppv"] / (f_stats["se"] + f_stats["ppv"])
    if use_f is None:
        use_f = f_f1 >= 0.5
    for f in range(k):
        if not use_f:
            fold_thr[str(f)]["F"] = 2.0
    for e in entries:
        t = fold_thr[str(e["fold"])]
        p = e["p"]
        e["yh_v3"] = B3.classify(p["V"], p["S"], p["F"], p["Q"], t).astype(np.int8)
        e["yh_v3_noq"] = B3.classify(p["V"], p["S"], p["F"], p["Q"], {**t, "Q": 2.0}).astype(np.int8)
    cv = {"v3": _tables(entries, "yh_v3", dbs), "v3_no_reject": _tables(entries, "yh_v3_noq", dbs),
          "v3_F_enabled": t_f, "v2_frozen_fold_thresholds": _tables(entries, "yh_v2", dbs),
          "v2_retuned_thresholds": _tables(entries, "yh_v2re", dbs)}
    # Q trade-off on all out-of-fold predictions (each t_Q applied with the nested V/S/F thresholds of each fold)
    tradeoff = {}
    for grp, sel in (("clean", lambda e: e["cond"] == "clean"), ("noisy", lambda e: e["cond"] != "clean")):
        rows = []
        es = [e for e in entries if sel(e)]
        for tq in Q_GRID:
            m = sum(confusion(e["y"], B3.classify(e["p"]["V"], e["p"]["S"], e["p"]["F"], e["p"]["Q"],
                                                  {**fold_thr[str(e["fold"])], "Q": tq})) for e in es)
            st = ec57_stats(m, sum(e["n_missed"] for e in es))
            rows.append(dict(t_Q=tq, V_se=st["V"]["se"], V_ppv=st["V"]["ppv"], S_se=st["S"]["se"],
                             S_ppv=st["S"]["ppv"], N_q_rate=st["N"]["q_rate"], V_q_rate=st["V"]["q_rate"],
                             S_q_rate=st["S"]["q_rate"], false_det_rejected=st["Q"]["false_det_rejected"],
                             rejected_frac=st["Q"]["rejected_frac"]))
        tradeoff[grp] = rows
    # final models and thresholds (from all out-of-fold predictions)
    thr, final_q_curve = tune_pool(entries, "p", use_f, True)
    X, y = cat(recs, "X"), cat(recs, "y")
    files = {}
    for c in MODELS:
        m = make_model(cfg).fit(X, target(y, c))
        p = MOD / f"BC3_{c}.txt"
        m.booster_.save_model(str(p))
        files[c] = dict(file=str(p), sha256=_sha(p))
    fold_models = {f: {c: dict(file=fp, sha256=_sha(Path(fp))) for c, fp in d.items()} for f, d in fold_files.items()}
    spec = dict(
        version="v3", classes=B3.CLASS_NAMES, class_codes={c: i for i, c in enumerate(B3.CLASS_NAMES)},
        decision="Q if p_Q>=t_Q; else V if p_V>=t_V; else F if p_F>=t_F; else S if p_S>=t_S; else N "
                 "(threshold > 1 disables a class)",
        models=files, thresholds=thr, feature_names=B3.FEATURE_NAMES, feature_groups=B3.GROUPS,
        training_databases=list(dbs), ltdb_status=ltdb_msg,
        noise_augmentation=dict(records=["nstdb/ma", "nstdb/bw"], snrs_db=list(SNRS), conditions=list(CONDS),
                                note="em and the NST test records are never used"),
        training_subjects=sorted({r["subject"] for r in recs}),
        training_beats={cond: {n: int(sum(np.sum(r["y"] == c) for r in recs if r["cond"] == cond))
                               for n, c in (("N", 0), ("S", 1), ("V", 2), ("F", 3), ("Q", 4), ("false_det", -2))}
                        for cond in CONDS},
        caps=dict(N=N_CAP, false_detections=U_CAP), F_enabled=bool(use_f),
        F_decision=dict(nested_cv_clean_F=f_stats, F1=f_f1, rule="F enabled in the decision only if nested-CV "
                        "clean F1 >= 0.5"),
        q_objective="mean of VEB F1 and SVEB F1 (EC57 accounting), pooled clean + ma + bw out-of-fold predictions",
        q_tradeoff=tradeoff, q_curve_final=final_q_curve, q_curves_per_fold=q_curves,
        cv_nested=cv, fold_models={f: {c: d["file"] for c, d in v.items()} for f, v in fold_models.items()},
        fold_model_sha256={f: {c: d["sha256"] for c, d in v.items()} for f, v in fold_models.items()},
        fold_thresholds=fold_thr, v2_retuned_fold_thresholds=fold_thr_v2re,
        record_fold=rf, lgbm_params=cfg["lgbm"], seed=cfg["seed"],
        note="CV statistics are on ALL beats our detector found in the held-out records (no N sub-sampling); "
             "Se also counts reference beats the detector missed. Thresholds for fold f are tuned on the other "
             "folds' out-of-fold predictions. Fv/Qv are neither VEB TP nor FP, Qs neither SVEB TP nor FP, and a "
             "device q on any beat is never a false positive (EC57 A.3.5.2).")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "model.json").write_text(json.dumps(_jsonable(spec), indent=1))
    summary(spec, dbs)
    return spec


def summary(spec, dbs):
    lines = []
    cv = spec["cv_nested"]
    for grp in ("clean", "noisy"):
        lines.append(f"== {grp} (nested CV, all beats of held-out records) ==")
        lines.append(f"{'model':28s} {'db':9s} " + " ".join(f"{c+' Se':>7s} {c+' +P':>7s}" for c in "NSVF"))
        for name in ("v2_frozen_fold_thresholds", "v2_retuned_thresholds", "v3_no_reject", "v3"):
            for db in ("all",) + tuple(dbs):
                st = cv[name][grp][db]
                lines.append(f"{name:28s} {db:9s} " + " ".join(f"{100*st[c]['se']:7.1f} {100*st[c]['ppv']:7.1f}"
                                                                for c in "NSVF"))
    lines.append(f"thresholds {spec['thresholds']}  F enabled: {spec['F_enabled']}")
    (OUT / "cv_summary.txt").write_text("\n".join(lines) + "\n")
    log.info("\n%s", "\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "features", "ablation", "train"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-ltdb", action="store_true", help="train without ltdb even if it verifies")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_config("config.yaml")
    root = D.data_root(cfg["data_dir"])
    build()
    dbs, msg = train_dbs(root)
    if a.no_ltdb:
        dbs, msg = BASE_DBS, msg + " (excluded by --no-ltdb)"
    log.info("training databases %s; %s", dbs, msg)
    rf = assign_folds(cfg, root, dbs)
    if a.stage in ("all", "features"):
        features(cfg, root, dbs, a.workers)
    if a.stage in ("all", "ablation"):
        ablation(cfg, root, dbs, rf)
    if a.stage in ("all", "train"):
        train(cfg, root, dbs, rf, msg)


if __name__ == "__main__":
    main()
