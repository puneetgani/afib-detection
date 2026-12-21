"""End-to-end experiment: features, inter-patient CV, held-out test, noise stress test, CNN, ensemble."""
from __future__ import annotations

import json
import logging
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from . import data as D
from .features import FEATURE_NAMES, add_context, window_feature_matrix
from .metrics import best_threshold, binary_metrics, smooth_probs
from .noise import add_noise, load_noise
from .osea import cached_osea, osea_detect, refine_peaks
from .qrs import bandpass, cached_xqrs, xqrs_detect
from .wfdb_eval import qrs_compare
from .windows import window_labels, window_starts

warnings.filterwarnings("ignore")
log = logging.getLogger("afib")


def load_config(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ----------------------------------------------------------------------------- splits
def all_records(root: Path) -> list[tuple[str, str]]:
    return [("afdb", r) for r in D.list_records("afdb", root)] + [("mitdb", r) for r in D.list_records("mitdb", root)]


MITDB_AF_SUBJECTS = {"mitdb/201", "mitdb/203", "mitdb/210", "mitdb/219", "mitdb/221", "mitdb/222"}


def make_splits(cfg: dict, root: Path) -> dict:
    """Subject-level held-out test set + CV folds on the rest, stratified by 'subject has AF'."""
    rng = np.random.default_rng(cfg["seed"])
    recs = all_records(root)
    subjects = sorted({D.subject_id(db, r) for db, r in recs})
    strata = {"afdb": [s for s in subjects if s.startswith("afdb")],
              "mitdb_af": [s for s in subjects if s in MITDB_AF_SUBJECTS],
              "mitdb_other": [s for s in subjects if s.startswith("mitdb") and s not in MITDB_AF_SUBJECTS]}
    test, folds = [], {i: [] for i in range(cfg["cv_folds"])}
    for name, ss in strata.items():
        ss = list(rng.permutation(ss))
        nt = max(1, int(round(cfg["test_fraction"] * len(ss))))
        test += ss[:nt]
        for j, s in enumerate(ss[nt:]):
            folds[j % cfg["cv_folds"]].append(s)
    return {"test": sorted(test), "folds": {str(k): sorted(v) for k, v in folds.items()}}


def noise_seed(*parts) -> int:
    return zlib.crc32("/".join(map(str, parts)).encode())


def noisy_signal(x, noise, db, rec, ntype, snr, fs):
    rng = np.random.default_rng(noise_seed(db, rec, ntype, snr))
    return add_noise(x, noise[ntype], snr, rng, fs)


# ----------------------------------------------------------------------------- per-record features
def _det_features(sig, beats, types, fs, wins, labels, af_thr, ctx_k):
    out = {}
    for W in wins:
        w = int(W * fs)
        st = window_starts(len(sig), fs, W)
        X = window_feature_matrix(sig, beats, st, w, fs)
        if types is not None:
            types = np.asarray(types)
            ex = np.full((len(st), 2), np.nan, dtype=np.float32)
            for i, s in enumerate(st):
                lo, hi = np.searchsorted(beats, [s, s + w])
                t = types[lo:hi]
                if len(t):
                    ex[i] = [np.mean(t == 5), np.mean(t == 13)]
            X = np.hstack([X, ex])
        out[W] = add_context(X, ctx_k)
    return out


TYPED_DETECTORS = ("osea", "ptd")   # detectors that also classify beats (adds frac_pvc / frac_unknown features)


def _detect(sig, fs, det):
    if det == "xqrs":
        return xqrs_detect(sig, fs), None
    if det == "ptd":                  # our own detector/classifier (firmware/beatdet), R peaks already localised
        from .beatdet import ptd_detect
        return ptd_detect(sig, fs)
    q, t = osea_detect(sig, fs)
    q = refine_peaks(sig, q, fs)
    order = np.argsort(q)
    return q[order], t[order]


def record_worker(args):
    cfg, db, rec, is_test = args
    root = D.data_root(cfg["data_dir"])
    fs = cfg["fs"]
    wins = cfg["windows_s"]
    r = D.load_record(db, rec, root, fs)
    sig = bandpass(r.signal, fs)
    key = f"{db}_{rec}"
    beats = {"ref": (np.sort(r.ref_beats), None),
             "xqrs": (np.sort(cached_xqrs(key, r.signal, fs, root)), None)}
    qo, to = cached_osea(key, r.signal, fs, root)
    o = np.argsort(qo)
    beats["osea"] = (qo[o], to[o])
    res = {"db": db, "rec": rec, "subject": r.subject, "n": len(sig), "fs_orig": r.fs_orig, "n_orig": r.n_orig,
           "ref_beat_ext": r.ref_beat_ext, "win": {}, "qrs": [], "noisy": {}}
    toorig = lambda q: np.round(np.asarray(q) * r.fs_orig / fs).astype(int)
    for det in ("xqrs", "osea"):
        c = qrs_compare(r.ref_beats_orig, toorig(beats[det][0]), r.fs_orig)
        res["qrs"].append(dict(db=db, rec=rec, detector=det, condition="clean", ref=r.ref_beat_ext, **c))
    for W in wins:
        w = int(W * fs)
        st = window_starts(len(sig), fs, W)
        y, keep, frac = window_labels(r.labels, st, w, cfg["af_threshold"])
        res["win"][W] = {"starts": st, "y": y, "keep": keep, "frac": frac, "X": {}}
    for det in cfg["detectors"]:
        q, t = beats[det]
        feats = _det_features(sig, q, t, fs, wins, r.labels, cfg["af_threshold"], cfg["context_k"])
        for W in wins:
            res["win"][W]["X"][det] = feats[W]
    # noisy copies: test subjects -> every noise type x SNR; dev subjects -> one random type per SNR (augmentation)
    noise = load_noise(root, fs)
    rng = np.random.default_rng(noise_seed(db, rec, "aug"))
    for snr in cfg["noise"]["snrs_db"]:
        types = cfg["noise"]["types"] if is_test else [cfg["noise"]["types"][rng.integers(len(cfg["noise"]["types"]))]]
        for nt in types:
            xn = noisy_signal(r.signal, noise, db, rec, nt, snr, fs)
            sn = bandpass(xn, fs)
            for det in ("xqrs", "osea"):
                q, t = _detect(xn, fs, det)
                if is_test:
                    c = qrs_compare(r.ref_beats_orig, toorig(q), r.fs_orig)
                    res["qrs"].append(dict(db=db, rec=rec, detector=det, condition=f"{nt}_{snr}dB",
                                           ref=r.ref_beat_ext, **c))
                feats = _det_features(sn, q, t, fs, wins, r.labels, cfg["af_threshold"], cfg["context_k"])
                for W in wins:
                    res["noisy"][(nt, snr, det, W)] = feats[W]
    return res


def prepare(cfg: dict, workers: int = 8) -> None:
    root = D.data_root(cfg["data_dir"])
    out = Path(cfg["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    splits = make_splits(cfg, root)
    (out / "splits.json").write_text(json.dumps(splits, indent=1))
    test = set(splits["test"])
    jobs = [(cfg, db, r, D.subject_id(db, r) in test) for db, r in all_records(root)]
    cache = root / "cache" / "features"
    cache.mkdir(parents=True, exist_ok=True)
    jobs = [j for j in jobs if not (cache / f"{j[1]}_{j[2]}.npz").exists()]
    log.info("computing features for %d records", len(jobs))
    with ProcessPoolExecutor(workers) as ex:
        for res in ex.map(record_worker, jobs):
            save_record_features(res, cache)
            log.info("done %s/%s", res["db"], res["rec"])


def save_record_features(res, cache: Path):
    arrs = {"meta": np.array(json.dumps({k: res[k] for k in ("db", "rec", "subject", "n", "fs_orig", "n_orig",
                                                             "ref_beat_ext")})),
            "qrs": np.array(json.dumps(res["qrs"]))}
    for W, d in res["win"].items():
        for k in ("starts", "y", "keep", "frac"):
            arrs[f"w{W}_{k}"] = d[k]
        for det, X in d["X"].items():
            arrs[f"w{W}_X_{det}"] = X
    for (nt, snr, det, W), X in res["noisy"].items():
        arrs[f"noisy_{nt}_{snr}_{det}_w{W}"] = X
    np.savez_compressed(cache / f"{res['db']}_{res['rec']}.npz", **arrs)


# ----------------------------------------------------------------------------- dataset assembly
class FeatureStore:
    def __init__(self, cfg, subdir: str = "features"):
        self.cfg = cfg
        root = D.data_root(cfg["data_dir"])
        self.files = sorted((root / "cache" / subdir).glob("*.npz"))
        self.recs = []
        for f in self.files:
            z = np.load(f, allow_pickle=False)
            meta = json.loads(str(z["meta"]))
            meta["z"] = {k: z[k] for k in z.files}
            meta["qrs"] = json.loads(str(z["qrs"]))
            self.recs.append(meta)

    def table(self, W, det, subjects, noisy=None, keep_only=True, aug=False):
        """Stack windows of the given subjects. noisy=(type, snr) selects a noisy copy (test subjects)."""
        Xs, ys, rid, st, kp = [], [], [], [], []
        for m in self.recs:
            if m["subject"] not in subjects:
                continue
            z = m["z"]
            k = z[f"w{W}_keep"]
            variants = []
            if noisy is None:
                variants.append(z[f"w{W}_X_{det}"])
            else:
                variants.append(z[f"noisy_{noisy[0]}_{noisy[1]}_{det}_w{W}"])
            if aug:
                variants += [z[key] for key in z if key.startswith("noisy_") and key.endswith(f"_{det}_w{W}")]
            for X in variants:
                sel = k if keep_only else np.ones_like(k)
                Xs.append(X[sel]); ys.append(z[f"w{W}_y"][sel]); kp.append(k[sel])
                rid += [f"{m['db']}/{m['rec']}"] * int(sel.sum()); st.append(z[f"w{W}_starts"][sel])
        return (np.vstack(Xs), np.concatenate(ys).astype(int), np.array(rid), np.concatenate(st),
                np.concatenate(kp))


# ----------------------------------------------------------------------------- models
def make_lgbm(cfg):
    import lightgbm as lgb
    return lgb.LGBMClassifier(random_state=cfg["seed"], verbose=-1, n_jobs=2, **cfg["lgbm"])


def tune_on(y, p, rid, st, kgrid):
    """Pick smoothing k and threshold maximising accuracy on validation predictions (kept windows)."""
    best = (-1, 0, 0.5)
    for k in kgrid:
        ps = smooth_probs(p["all"], rid["all"], st["all"], k)[p["keep_mask"]]
        t = best_threshold(y, ps)
        acc = np.mean((ps >= t) == y)
        if acc > best[0]:
            best = (acc, k, t)
    return {"k": best[1], "thr": best[2], "val_acc": best[0]}


def _pack(p_all, rid_all, st_all, keep_all):
    return {"all": p_all, "keep_mask": keep_all.astype(bool)}, {"all": rid_all}, {"all": st_all}


def run_gbm(cfg, fs_: FeatureStore, splits, W, det, aug=False):
    """Inter-patient CV on dev subjects + final held-out test (+ noisy test when det != ref)."""
    folds = {int(k): set(v) for k, v in splits["folds"].items()}
    dev = set().union(*folds.values())
    test = set(splits["test"])
    kgrid = cfg["smooth_k_grid"]
    oof = {}
    for f, fsub in folds.items():
        Xtr, ytr, *_ = fs_.table(W, det, dev - fsub, aug=aug)
        m = make_lgbm(cfg).fit(Xtr, ytr)
        Xa, ya, ra, sa, ka = fs_.table(W, det, fsub, keep_only=False)
        oof[f] = dict(p=m.predict_proba(Xa)[:, 1], y=ya, rid=ra, st=sa, keep=ka)
    res = cv_report(oof, kgrid)
    # final model on all dev subjects; k/threshold from pooled OOF
    Xtr, ytr, *_ = fs_.table(W, det, dev, aug=aug)
    m = make_lgbm(cfg).fit(Xtr, ytr)
    tune = res["final_tune"]
    Xa, ya, ra, sa, ka = fs_.table(W, det, test, keep_only=False)
    pt = m.predict_proba(Xa)[:, 1]
    res["test_clean"] = eval_preds(pt, ya, ra, sa, ka, tune)
    res["test_pred"] = dict(p=pt, y=ya, rid=ra, st=sa, keep=ka)
    res["test_noisy"] = {}
    if det != "ref":
        for nt in cfg["noise"]["types"]:
            for snr in cfg["noise"]["snrs_db"]:
                Xn, yn, rn, sn, kn = fs_.table(W, det, test, noisy=(nt, snr), keep_only=False)
                res["test_noisy"][f"{nt}_{snr}"] = eval_preds(m.predict_proba(Xn)[:, 1], yn, rn, sn, kn, tune)
                res.setdefault("test_noisy_pred", {})[f"{nt}_{snr}"] = dict(
                    p=m.predict_proba(Xn)[:, 1], y=yn, rid=rn, st=sn, keep=kn)
    res["model"] = m
    return res


def eval_preds(p, y, rid, st, keep, tune):
    ps = smooth_probs(p, rid, st, tune["k"])
    keep = keep.astype(bool)
    out = binary_metrics(y[keep], ps[keep], tune["thr"])
    out["smooth_k"] = tune["k"]
    return out


def cv_report(oof, kgrid):
    """Per fold: k/threshold tuned on the OTHER folds' out-of-fold predictions (validation folds only)."""
    per_fold, pooled_p, pooled_y = [], [], []
    for f in oof:
        others = [g for g in oof if g != f]
        cat = lambda key: np.concatenate([oof[g][key] for g in others])
        P, R, S = _pack(cat("p"), cat("rid"), cat("st"), cat("keep"))
        yk = cat("y")[cat("keep").astype(bool)]
        tune = tune_on(yk, P, R, S, kgrid)
        o = oof[f]
        mtr = eval_preds(o["p"], o["y"], o["rid"], o["st"], o["keep"], tune)
        per_fold.append(mtr)
        ps = smooth_probs(o["p"], o["rid"], o["st"], tune["k"])
        kk = o["keep"].astype(bool)
        pooled_p.append(ps[kk] - tune["thr"] + 0.5)  # shift so that 0.5 == fold threshold
        pooled_y.append(o["y"][kk])
    allk = lambda key: np.concatenate([oof[g][key] for g in oof])
    P, R, S = _pack(allk("p"), allk("rid"), allk("st"), allk("keep"))
    final_tune = tune_on(allk("y")[allk("keep").astype(bool)], P, R, S, kgrid)
    pooled = binary_metrics(np.concatenate(pooled_y), np.clip(np.concatenate(pooled_p), 0, 1), 0.5)
    accs = [m["accuracy"] for m in per_fold]
    return {"cv_pooled": pooled, "cv_folds": per_fold, "cv_acc_mean": float(np.mean(accs)),
            "cv_acc_std": float(np.std(accs)), "final_tune": final_tune, "oof": oof}


def window_level_split(cfg, fs_: FeatureStore, W, det):
    """OPTIMISTIC comparison only: random 80/20 split of windows ignoring patients."""
    from sklearn.model_selection import train_test_split
    subj = {m["subject"] for m in fs_.recs}
    X, y, *_ = fs_.table(W, det, subj)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=cfg["seed"], stratify=y)
    m = make_lgbm(cfg).fit(Xtr, ytr)
    return binary_metrics(yte, m.predict_proba(Xte)[:, 1], 0.5)
