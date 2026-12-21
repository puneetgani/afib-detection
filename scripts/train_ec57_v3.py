"""AF model v3: v2's AF detector with the v3 beat classifier (results/beatclass_v3/model.json) feeding the
beat-class window features. Training data: afdb + ltafdb only (MIT-BIH / NST never read before the test stage).

Differences from v2 (scripts/train_ec57_v2.py):
  * Beat classes from afib_detect.beatclass_v3 (S +P +13 / V +P +4..12 points over v2 in patient-grouped CV).
    Cross-fitted: ltafdb records (in the v3 beat-classifier training set) get classes from the v3 fold model
    that did not see them; afdb records from the final v3 model.
  * Window features: the same 9 beat-class columns as v2 (frac_S, frac_V, NN irregularity). frac_F / frac_Q are
    not added: v3's F and Q decisions are disabled (thresholds > 1), so they would be constant zero.

Stages: features (this file); train / test reuse v2's code on the v3 cache.
Usage: PYTHONPATH=src:scripts .venv/bin/python scripts/train_ec57_v3.py --stage features --workers 3
"""
from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import train_ec57 as V1
import train_ec57_v2 as V2
from afib_detect import beatclass_v3 as B3
from afib_detect import data as D
from afib_detect.beatdet import build, cached_ptd, ptd_detect
from afib_detect.noise import load_noise
from afib_detect.pipeline import load_config, noisy_signal
from afib_detect.qrs import bandpass

SUBDIR = "features_ec57_v3"
NB = V2.NB                                   # same 35 base columns as v2
NBC = 9                                      # beat-class window columns (v2's set)
BC_SPEC = Path("results/beatclass_v3/model.json")
SOFT_FEATURES = ["mean_pS", "frac_pS50", "mean_pV"]   # --soft: beat-classifier probabilities, not hard labels
WORKER_PEAK_GB = 1.6
log = logging.getLogger("ec57v3")


def safe_workers(requested: int, reserve_gb: float = 2.0) -> int:
    import psutil
    avail = psutil.virtual_memory().available / 2**30
    return max(1, min(requested, int((avail - reserve_gb) // WORKER_PEAK_GB)))


def soft_window(beats, p, starts, w):
    """Per window: mean p_S, fraction of beats with p_S >= 0.5, mean p_V (>= 4 beats, else NaN)."""
    X = np.full((len(starts), len(SOFT_FEATURES)), np.nan, dtype=np.float32)
    for k, s in enumerate(starts):
        lo, hi = np.searchsorted(beats, [s, s + w])
        if hi - lo >= 4:
            ps = p["S"][lo:hi]
            X[k] = (ps.mean(), np.mean(ps >= 0.5), p["V"][lo:hi].mean())
    return X


def _classes(bc, sig_bp, beats, types, fs):
    """Hard classes and probabilities from one beat-feature pass."""
    if len(beats) == 0:
        return np.zeros(0, np.int64), {c: np.zeros(0) for c in bc.MODELS}
    p = bc.predict_proba(B3.beat_features(sig_bp, beats, types, fs))
    return B3.classify(p["V"], p["S"], p["F"], p["Q"], bc.thr), p


def worker(args):
    cfg, db, rec, soft = args
    sub = SUBDIR + ("_soft" if soft else "")
    root = D.data_root(cfg["data_dir"])
    fs, W = cfg["fs"], V1.W
    bc = B3.classifier_for(json.loads(BC_SPEC.read_text()), db, rec)
    z = dict(np.load(root / "cache" / V1.SUBDIR / f"{db}_{rec}.npz"))
    r = D.load_record(db, rec, root, fs)
    st = z[f"w{W}_starts"]
    w = int(W * fs)
    out = {k: z[k] for k in ("meta", "qrs", f"w{W}_starts", f"w{W}_y", f"w{W}_keep", f"w{W}_frac")}
    out[f"w{W}_valid"] = np.array([not np.any(r.labels[s:s + w] == D.UNKNOWN) for s in st])
    beats, types = cached_ptd(f"{db}_{rec}", r.signal, fs, root)
    cls, p = _classes(bc, bandpass(r.signal, fs), beats, types, fs)
    extra = lambda b, pp: [soft_window(b, pp, st, w)] if soft else []
    out[f"w{W}_X_ptd"] = np.hstack([z[f"w{W}_X_ptd"][:, :NB - NBC], B3.window_features(beats, cls, st, w, fs)[:, :NBC]]
                                   + extra(beats, p))
    if soft:                                   # per-beat cache: later window-feature variants need no beat pass
        out["beats"], out["pS"], out["pV"] = beats, p["S"].astype(np.float32), p["V"].astype(np.float32)
    out[f"w{W}_beatclass_counts"] = np.bincount(cls, minlength=5)
    noise = load_noise(root, fs)
    for key in [k for k in z if k.startswith("noisy_") and k.endswith(f"_ptd_w{W}") and not k.startswith("noisy_em_")]:
        _, nt, snr, *_ = key.split("_")
        xn = noisy_signal(r.signal, noise, db, rec, nt, int(snr), fs)
        qn, tn = ptd_detect(xn, fs)
        cn, pn = _classes(bc, bandpass(xn, fs), qn, tn, fs)
        out[key] = np.hstack([z[key][:, :NB - NBC], B3.window_features(qn, cn, st, w, fs)[:, :NBC]] + extra(qn, pn))
    np.savez_compressed(root / "cache" / sub / f"{db}_{rec}.npz", **out)
    return db, rec, out[f"w{W}_beatclass_counts"].tolist()


def features(cfg, root, workers, soft=False):
    sub = SUBDIR + ("_soft" if soft else "")
    (root / "cache" / sub).mkdir(parents=True, exist_ok=True)
    jobs = [(cfg, db, r, soft) for db, r in V1.train_records(root) if not (root / "cache" / sub / f"{db}_{r}.npz").exists()]
    jobs.sort(key=lambda j: j[1] != "ltafdb")                     # long records first
    n = safe_workers(workers)
    if n < workers:
        log.warning("only enough free RAM for %d of %d requested workers", n, workers)
    log.info("v3 AF features for %d records, %d workers", len(jobs), n)
    with ProcessPoolExecutor(n) as ex:
        for db, rec, counts in ex.map(worker, jobs):
            log.info("done %s/%s  N/S/V/F/Q %s", db, rec, counts)


# ----------------------------------------------------------------------------- train: v2 CV + hysteresis
ON_D = (0.0, 0.05, 0.1, 0.15, 0.2)          # on threshold = window-accuracy threshold + d
OFF_D = (0.0, 0.1, 0.2, 0.3)                # off threshold = on - d (0 = v2's plain threshold)
OUT = Path("results/ec57")
_R = _PS = None


def _init(recs, ps):
    global _R, _PS
    _R, _PS = recs, ps


def _decide(p, op):
    from afib_detect import af_v3 as A
    from afib_detect import ec57 as E
    return E.postprocess(A.hysteresis(p, op["on"], op["off"]), op["min_af"], op["min_gap"])


def _eval(op):
    s = V2.window_episode_stats(_R, [_decide(p, op) for p in _PS])
    return V1.objective(s), s


def _smooth(recs, k):
    from afib_detect.metrics import smooth_probs
    return [smooth_probs(r["p"], np.zeros(len(r["p"])), r["st"], k) for r in recs]


def tune_h(recs, kgrid, workers=2):
    """v1's (k, thr) by window accuracy, then (on, off, min_af, min_gap) by the episode objective. The grid holds
    v2's rule (on = off = thr), so on the tuning data hysteresis can only tie or win; ties -> least processing."""
    base = V1.tune(recs, kgrid)
    ps = _smooth(recs, base["k"])
    light = [{k: r[k] for k in ("frac", "valid")} for r in recs]
    pairs = []
    for a in ON_D:
        on = round(min(base["thr"] + a, 0.99), 3)
        for d in OFF_D:
            if (on, off := round(max(on - d, 0.01), 3)) not in pairs:   # off derived from the capped on
                pairs.append((on, off))
    grid = [dict(on=on, off=off, min_af=m, min_gap=g) for on, off in pairs
            for m in V1.MIN_AF_GRID for g in V1.MIN_GAP_GRID]
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(light, ps)) as ex:
        res = list(ex.map(_eval, grid, chunksize=20))
    i = max(range(len(grid)), key=lambda i: (res[i][0], -grid[i]["min_af"] - grid[i]["min_gap"]
                                             - (grid[i]["on"] - grid[i]["off"]) - (grid[i]["on"] - base["thr"])))
    v2_rule = next(j for j, g in enumerate(grid) if g["on"] == g["off"] == round(base["thr"], 3)
                   and (g["min_af"], g["min_gap"]) == (base["min_af"], base["min_gap"]))
    return dict(k=base["k"], thr=base["thr"], **grid[i], val_objective=res[i][0], val_episode_stats=res[i][1],
                v2_rule_val_objective=res[v2_rule][0])


def cv_variant_h(cfg, fs_, aug, folds):
    """v1/v2's CV (same folds, same models) scored twice: v2's rule (V1.tune) and hysteresis (tune_h), nested."""
    from afib_detect.pipeline import make_lgbm
    dev = set().union(*folds)
    oof = []
    for f, fsub in enumerate(folds):
        Xtr, ytr, *_ = fs_.table(V1.W, V1.DET, dev - fsub, aug=aug)
        m = make_lgbm(cfg).fit(Xtr, ytr)
        for r in V2.record_views(fs_, fsub):
            r["p"], r["fold"] = m.predict_proba(r["X"])[:, 1], f
            del r["X"]
            oof.append(r)
        log.info("aug=%s fold %d trained", aug, f)
    out = {}
    for rule in ("v2_rule", "hysteresis"):
        recs_all, ys_all, per_fold = [], [], []
        for f in range(len(folds)):
            other = [r for r in oof if r["fold"] != f]
            held = [r for r in oof if r["fold"] == f]
            if rule == "v2_rule":
                op = V1.tune(other, cfg["smooth_k_grid"])
                ys = [y for _, y in V1.apply_op(held, op)]
                op = {**op, "on": op["thr"], "off": op["thr"]}
            else:
                op = tune_h(other, cfg["smooth_k_grid"])
                ys = [_decide(p, op) for p in _smooth(held, op["k"])]
            recs_all += held; ys_all += ys
            per_fold.append({k: op[k] for k in ("k", "thr", "on", "off", "min_af", "min_gap")})
        ep = V2.window_episode_stats(recs_all, ys_all)
        out[rule] = dict(cv_episode=ep, cv_objective=V1.objective(ep), fold_operating_points=per_fold)
        log.info("aug=%s %-10s CV episode %s objective %.4f", aug, rule,
                 {k: round(float(x), 4) for k, x in ep.items()}, out[rule]["cv_objective"])
    out["final_operating_point"] = {k: v for k, v in tune_h(oof, cfg["smooth_k_grid"]).items()
                                    if k != "val_episode_stats"}
    return dict(aug=aug, **out)


def train(cfg, root, soft=False):
    import hashlib
    from afib_detect.experiment import _jsonable
    from afib_detect.features import FEATURE_NAMES
    from afib_detect.beatdet import SRC as BEATDET_SRC
    from afib_detect.pipeline import FeatureStore, make_lgbm
    V1.window_episode_stats = V2.window_episode_stats
    V1.record_views = V2.record_views
    nb = NB + (len(SOFT_FEATURES) if soft else 0)
    V2.NB = nb                                 # V2.recontext appends context of the first nb columns
    fs_ = FeatureStore(cfg, SUBDIR + ("_soft" if soft else ""))
    have = {(m["db"], m["rec"]) for m in fs_.recs}
    assert have == set(V1.train_records(root)), "v3 feature cache is not exactly the training records"
    V2.recontext(fs_, V1.W, V1.KS)
    subjects = sorted({m["subject"] for m in fs_.recs})
    folds = V1.make_folds(subjects, cfg["cv_folds"], cfg["seed"])
    variants = {aug: cv_variant_h(cfg, fs_, aug, folds) for aug in (False, True)}
    best = max(variants.values(), key=lambda v: v["hysteresis"]["cv_objective"])
    name = f"E57v3_ptd_bc3{'s' if soft else ''}{'_aug' if best['aug'] else ''}_w{V1.W}_ctx{'-'.join(map(str, V1.KS))}"
    Xtr, ytr, *_ = fs_.table(V1.W, V1.DET, set(subjects), aug=best["aug"])
    m = make_lgbm(cfg).fit(Xtr, ytr)
    mpath = Path("models") / f"{name}.txt"
    m.booster_.save_model(str(mpath))
    bc = json.loads(BC_SPEC.read_text())
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    op = best["final_operating_point"]
    v2cv = json.loads((OUT / "model_v2.json").read_text())["cv"]
    spec = dict(name=name, version=3, model_file=str(mpath), model_sha256=sha(mpath),
                beatdet_sha256=sha(BEATDET_SRC), beatclass_spec=str(BC_SPEC), beatclass_spec_sha256=sha(BC_SPEC),
                beatclass_models={c: dict(file=v["file"], sha256=sha(v["file"])) for c, v in bc["models"].items()},
                beatclass_thresholds=bc["thresholds"], window_s=V1.W, context_scales=V1.KS, detector=V1.DET,
                fs=cfg["fs"], n_base_features=nb, soft_features=soft,
                operating_point={k: op[k] for k in ("k", "thr", "on", "off", "min_af", "min_gap")},
                selection="v3: v2 with v3 beat classes (cross-fitted) and hysteresis; variant and operating point "
                          "chosen by nested CV on afdb + ltafdb only",
                augmentation_noise=["ma", "bw"], training_databases=list(V1.TRAIN_DBS), training_subjects=subjects,
                beatclass_training_databases=bc["training_databases"],
                beatclass_training_subjects=bc["training_subjects"], training_windows=int(len(ytr)),
                feature_names=FEATURE_NAMES + ["frac_pvc", "frac_unknown"] + B3.WINDOW_FEATURES[:NBC]
                + (SOFT_FEATURES if soft else []),
                cv={str(a): {k: v[k] for k in ("v2_rule", "hysteresis")} for a, v in variants.items()},
                v2_cv_for_comparison={a: {k: c[k] for k in ("cv_episode", "cv_objective")} for a, c in v2cv.items()})
    (OUT / f"model_v3{'_soft' if soft else ''}.json").write_text(json.dumps(_jsonable(spec), indent=1))
    log.info("frozen v3 model %s, operating point %s", name, spec["operating_point"])
    for a, c in v2cv.items():
        log.info("v2 stored CV aug=%s episode %s objective %.4f", a,
                 {k: round(float(x), 4) for k, x in c["cv_episode"].items()}, c["cv_objective"])
    return spec


# ----------------------------------------------------------------------------- EC57 test of the frozen v3 device
SYM = np.array(["N", "S", "V", "F", "Q"])
ANN_DIR = OUT / "annotations_v3"


def run_device(args) -> dict:
    """Frozen v3 device on one EC57 record: beats -> v3 beat classes -> AF (hysteresis); writes .ec57 annotations."""
    spec, bcspec, db, rec, root = args
    import lightgbm as lgb
    from afib_detect import ec57 as E
    from afib_detect.features import add_context
    from afib_detect.pipeline import _det_features
    from afib_detect.windows import window_starts
    assert not spec.get("soft_features", False), "test stage implements the hard-label v3 device only"
    fs, W, nb = spec["fs"], spec["window_s"], spec["n_base_features"]
    r = D.load_record(db, rec, root, fs)
    beats, types = ptd_detect(r.signal, fs)
    sig = bandpass(r.signal, fs)
    cls = B3.BeatClassifierV3(bcspec).predict(sig, beats, types, fs)
    st = window_starts(len(sig), fs, W)
    w = int(W * fs)
    base = np.hstack([_det_features(sig, beats, types, fs, [W], None, 0.5, 0)[W],
                      B3.window_features(beats, cls, st, w, fs)[:, :NBC]])
    assert base.shape[1] == nb
    X = np.hstack([base] + [add_context(base, k)[:, nb:] for k in spec["context_scales"]])
    p = lgb.Booster(model_file=spec["model_file"]).predict(X)
    yhat = _decide(_smooth([dict(p=p, st=st)], spec["operating_point"]["k"])[0], spec["operating_point"])
    to0 = lambda q: np.round(np.asarray(q) * r.fs_orig / fs).astype(np.int64)
    mask0 = E.window_mask(yhat, to0(st), r.n_orig)
    beats0 = np.clip(to0(beats), 0, r.n_orig - 1)
    E.write_test_annotations_classes(ANN_DIR / db, rec, r.fs_orig, beats0, SYM[cls], mask0)
    base_path = str(ANN_DIR / db / rec)
    s = E.score_record(db, rec, root, base_path)
    s.update({k: v for k, v in E.score_record_classes(db, rec, root, base_path).items() if k not in ("db", "rec")})
    s["device_class_counts"] = np.bincount(cls, minlength=5).tolist()
    return s


def test(cfg, root, workers) -> dict:
    import hashlib
    from afib_detect import ec57 as E
    from afib_detect.beatdet import SRC as BEATDET_SRC
    from afib_detect.experiment import _jsonable
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    spec = json.loads((OUT / "model_v3.json").read_text())
    bcspec = json.loads(BC_SPEC.read_text())
    assert sha(spec["model_file"]) == spec["model_sha256"]
    assert sha(BEATDET_SRC) == spec["beatdet_sha256"]
    assert sha(BC_SPEC) == spec["beatclass_spec_sha256"]
    for c, m in spec["beatclass_models"].items():
        assert sha(m["file"]) == m["sha256"], c
    recs = E.ec57_records(root, include_paced=True)
    train_subj = set(spec["training_subjects"]) | set(spec["beatclass_training_subjects"])
    leaked = {E.source_subject(db, r) for db, r in recs} & train_subj
    assert not leaked, f"EC57 test subjects used in training: {leaked}"
    n = safe_workers(workers)
    log.info("EC57 v3 test on %d records, %d workers", len(recs), n)
    with ProcessPoolExecutor(n) as ex:
        rows = list(ex.map(run_device, [(spec, bcspec, db, r, root) for db, r in recs]))
    for x in rows:
        x["paced"] = x["db"] == "mitdb" and x["rec"] in D.MITDB_PACED
    res = dict(model=spec["name"], operating_point=spec["operating_point"], records=rows, summary={})
    for name, sel in (("MIT-BIH", "mitdb"), ("NST", "nstdb")):
        rr = [x for x in rows if x["db"] == sel and not x["paced"]]
        res["summary"][name] = dict(
            n_records=len(rr),
            qrs_gross=E.gross_qrs(rr), qrs_average=E.average_qrs(rr), qrs_gross_ci95=E.bootstrap_ci(rr, E.gross_qrs),
            af_gross=E.gross_af(rr), af_average=E.average_af(rr), af_gross_ci95=E.bootstrap_ci(rr, E.gross_af),
            afib_only_gross=E.gross_af(rr, "afib_only"), afib_only_average=E.average_af(rr, "afib_only"),
            detection_delay_s=V1._delay_stats(rr), false_af_episodes=sum(x["af"]["FP"] for x in rr),
            beat_gross=E.gross_beat_class(rr), beat_average=E.average_beat_class(rr),
            beat_gross_ci95=E.bootstrap_ci(rr, E.gross_beat_class),
            runs_v_gross=E.gross_runs(rr, "runs_v"), runs_v_average=E.average_runs(rr, "runs_v"),
            runs_s_gross=E.gross_runs(rr, "runs_s"), runs_s_average=E.average_runs(rr, "runs_s"))
    (OUT / "ec57_results_v3.json").write_text(json.dumps(_jsonable(res), indent=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["features", "train", "test"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--soft", action="store_true", help="add beat-classifier probability window features")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_config("config.yaml")
    root = D.data_root(cfg["data_dir"])
    build()
    if a.stage == "features":
        features(cfg, root, a.workers, a.soft)
    elif a.stage == "train":
        train(cfg, root, a.soft)
    else:
        res = test(cfg, root, a.workers)
        for k, v in res["summary"].items():
            log.info("%s AF gross %s | beats %s | false AF episodes %d", k,
                     {x: round(float(y), 4) for x, y in v["af_gross"].items()},
                     {x: round(float(v["beat_gross"][x]), 4) for x in ("veb_se", "veb_ppv", "sveb_se", "sveb_ppv")},
                     v["false_af_episodes"])


if __name__ == "__main__":
    main()
