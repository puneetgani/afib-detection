"""Train the beat classifier (N / S / V) on svdb + incartdb + ltafdb only. MIT-BIH / NST are never read here.

1. features: for each training record, beats from our detector (firmware/beatdet) are matched to the reference
   labels (150 ms) and described by afib_detect.beatclass.beat_features. All S and V beats are kept, plus up to
   N_PER_RECORD random N beats (24-h ltafdb records would otherwise dominate). Cached in data/cache/beatclass/.
2. train: patient-grouped 5-fold CV (INCART grouped by patient, 75 records -> 32 patients), stratified by
   database. Two one-vs-rest LightGBM models (V vs rest, S vs rest). Each fold's decision thresholds are tuned on
   the other folds' out-of-fold predictions (max F1 per class), so the CV figures are honest. Final models on
   all training records, thresholds from all out-of-fold predictions; frozen to results/beatclass/model.json.

Usage: PYTHONPATH=src:scripts python scripts/train_beatclass.py [--stage all|features|train] [--workers 6]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from afib_detect import beatclass as B
from afib_detect import data as D
from afib_detect.beatdet import build, cached_ptd
from afib_detect.experiment import _jsonable
from afib_detect.pipeline import load_config, make_lgbm
from afib_detect.qrs import bandpass

TRAIN_DBS = ("svdb", "incartdb", "ltafdb")
N_PER_RECORD = 4000
SUBDIR = "beatclass"
OUT = Path("results/beatclass")
log = logging.getLogger("beatclass")


def records(root):
    return [(db, r) for db in TRAIN_DBS for r in D.list_records(db, root)]


def worker(args):
    cfg, db, rec = args
    root = D.data_root(cfg["data_dir"])
    fs = cfg["fs"]
    r = D.load_record(db, rec, root, fs)
    beats, types = cached_ptd(f"{db}_{rec}", r.signal, fs, root)
    ref_s, ref_c = B.reference_labels(db, rec, root, fs)
    y = B.match_labels(beats, ref_s, ref_c, fs)
    seed = int.from_bytes(hashlib.sha256(f"{db}/{rec}".encode()).digest()[:4], "little")
    rng = np.random.default_rng(seed)
    n_idx = np.flatnonzero(y == B.N_CLASS)
    keep = np.sort(np.r_[np.flatnonzero((y == B.S_CLASS) | (y == B.V_CLASS)),
                         rng.choice(n_idx, min(N_PER_RECORD, len(n_idx)), replace=False)])
    X = B.beat_features(bandpass(r.signal, fs), beats, types, fs, keep)
    out = root / "cache" / SUBDIR / f"{db}_{rec}.npz"
    np.savez_compressed(out, X=X, y=y[keep], subject=D.subject_id(db, rec), db=db, rec=rec,
                        n_detected=len(beats), n_unmatched=int(np.sum(y == -2)),
                        n_by_class=np.bincount(y[y >= 0], minlength=3))
    return db, rec, len(keep)


def features(cfg, root, workers):
    (root / "cache" / SUBDIR).mkdir(parents=True, exist_ok=True)
    jobs = [(cfg, db, r) for db, r in records(root) if not (root / "cache" / SUBDIR / f"{db}_{r}.npz").exists()]
    log.info("beat features for %d records", len(jobs))
    with ProcessPoolExecutor(workers) as ex:
        for db, rec, n in ex.map(worker, jobs):
            log.info("done %s/%s (%d beats)", db, rec, n)


def load(root):
    recs = []
    for f in sorted((root / "cache" / SUBDIR).glob("*.npz")):
        z = np.load(f)
        recs.append(dict(X=z["X"], y=z["y"], subject=str(z["subject"]), db=str(z["db"]), rec=str(z["rec"])))
    have = {(r["db"], r["rec"]) for r in recs}
    assert have == set(records(root)), "beat feature cache is not exactly the training records"
    return recs


def folds_by_subject(recs, k, seed):
    rng = np.random.default_rng(seed)
    out = {}
    for db in TRAIN_DBS:
        subs = sorted({r["subject"] for r in recs if r["db"] == db})
        for j, s in enumerate(rng.permutation(subs)):
            out[s] = j % k
    return out


def best_f1_threshold(y, p):
    grid = np.linspace(0.02, 0.98, 97)
    f1 = []
    for t in grid:
        yh = p >= t
        tp = np.sum(yh & y); fp = np.sum(yh & ~y); fn = np.sum(~yh & y)
        f1.append(2 * tp / max(1, 2 * tp + fp + fn))
    return float(grid[int(np.argmax(f1))])


def class_stats(y, yhat):
    out = {}
    for c, name in enumerate(B.CLASS_NAMES):
        tp = int(np.sum((yhat == c) & (y == c))); fn = int(np.sum((yhat != c) & (y == c)))
        fp = int(np.sum((yhat == c) & (y != c)))
        out[name] = dict(se=tp / max(1, tp + fn), ppv=tp / max(1, tp + fp), tp=tp, fn=fn, fp=fp)
    return out


def train(cfg, root):
    recs = load(root)
    fold_of = folds_by_subject(recs, cfg["cv_folds"], cfg["seed"])
    for r in recs:
        r["fold"] = fold_of[r["subject"]]
    k = cfg["cv_folds"]
    cat = lambda rs, key: np.concatenate([r[key] for r in rs])
    fold_files = {}
    for f in range(k):
        tr = [r for r in recs if r["fold"] != f]
        X, y = cat(tr, "X"), cat(tr, "y")
        mv = make_lgbm(cfg).fit(X, (y == B.V_CLASS).astype(int))
        ms = make_lgbm(cfg).fit(X, (y == B.S_CLASS).astype(int))
        # fold models are kept for cross-fitting: beat classes of a training record for the AF model come from
        # the fold model that did not see it
        for name, m in (("V", mv), ("S", ms)):
            p = Path("models") / "beatclass_folds" / f"BC_{name}_fold{f}.txt"
            p.parent.mkdir(parents=True, exist_ok=True)
            m.booster_.save_model(str(p))
            fold_files.setdefault(str(f), {})[name] = str(p)
        for r in recs:
            if r["fold"] == f:
                r["pv"], r["ps"] = mv.predict_proba(r["X"])[:, 1], ms.predict_proba(r["X"])[:, 1]
        log.info("fold %d done", f)
    # nested thresholds: fold f scored with thresholds tuned on the other folds
    yh_all, y_all, db_all, fold_thr = [], [], [], {}
    for f in range(k):
        other = [r for r in recs if r["fold"] != f]
        yo = cat(other, "y")
        tv = best_f1_threshold(yo == B.V_CLASS, cat(other, "pv"))
        ts = best_f1_threshold(yo == B.S_CLASS, cat(other, "ps"))
        fold_thr[str(f)] = dict(V=tv, S=ts)
        for r in recs:
            if r["fold"] == f:
                yh_all.append(B.classify(r["pv"], r["ps"], tv, ts)); y_all.append(r["y"])
                db_all.append(np.full(len(r["y"]), r["db"]))
    yh, yy, dbs = np.concatenate(yh_all), np.concatenate(y_all), np.concatenate(db_all)
    cv = {"all": class_stats(yy, yh), **{db: class_stats(yy[dbs == db], yh[dbs == db]) for db in TRAIN_DBS}}
    tv = best_f1_threshold(cat(recs, "y") == B.V_CLASS, cat(recs, "pv"))
    ts = best_f1_threshold(cat(recs, "y") == B.S_CLASS, cat(recs, "ps"))
    X, y = cat(recs, "X"), cat(recs, "y")
    OUT.mkdir(parents=True, exist_ok=True)
    files = {}
    for c, name in ((B.V_CLASS, "V"), (B.S_CLASS, "S")):
        m = make_lgbm(cfg).fit(X, (y == c).astype(int))
        p = Path("models") / f"BC_{name}.txt"
        m.booster_.save_model(str(p))
        files[name] = dict(file=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    spec = dict(models=files, thresholds=dict(V=tv, S=ts), feature_names=B.FEATURE_NAMES,
                classes=B.CLASS_NAMES, training_databases=list(TRAIN_DBS),
                training_subjects=sorted({r["subject"] for r in recs}),
                training_beats={n: int(np.sum(y == c)) for c, n in enumerate(B.CLASS_NAMES)},
                n_per_record_cap=N_PER_RECORD, cv_nested=cv,
                fold_models=fold_files, fold_thresholds=fold_thr,
                record_fold={f"{r['db']}/{r['rec']}": r["fold"] for r in recs},
                note="N beats sub-sampled per record, so CV +P for S / V is not the +P on full records")
    (OUT / "model.json").write_text(json.dumps(_jsonable(spec), indent=1))
    for db, st in cv.items():
        log.info("CV %-8s V Se %.3f +P %.3f | S Se %.3f +P %.3f", db, st["V"]["se"], st["V"]["ppv"],
                 st["S"]["se"], st["S"]["ppv"])
    return spec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "features", "train"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_config("config.yaml")
    root = D.data_root(cfg["data_dir"])
    build()
    if a.stage in ("all", "features"):
        features(cfg, root, a.workers)
    if a.stage in ("all", "train"):
        train(cfg, root)


if __name__ == "__main__":
    main()
