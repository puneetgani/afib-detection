"""AF model v2: adds beat-by-beat classification (N / S / V) to the AF detector. Training data: afdb + ltafdb only.

Differences from v1 (scripts/train_ec57.py), all designed and selected on training data only:
  * 9 extra per-window features from beat classes (afib_detect.beatclass.WINDOW_FEATURES): fractions of S and V
    beats and RR irregularity of NN intervals (both beats N), so sinus rhythm with ectopy is not read as AF.
    Beat classes of training records are cross-fitted: a record the beat classifier was trained on gets its
    classes from the beat-CV fold model that did not see it; other records from the final beat model.
  * Operating-point tuning ignores windows without a reference rhythm annotation (v1 counted them as non-AF,
    which penalised correct AF calls before the first annotation of a record).
  * Everything else (CV design, variants, operating-point grid, freezing) is reused from v1.

Usage: PYTHONPATH=src:scripts python scripts/train_ec57_v2.py --stage features|train [--workers 6]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import train_ec57 as V1
from afib_detect import beatclass as B
from afib_detect import data as D
from afib_detect.beatdet import SRC as BEATDET_SRC, build, cached_ptd, ptd_detect
from afib_detect.experiment import _jsonable
from afib_detect.features import FEATURE_NAMES, add_context
from afib_detect.noise import load_noise
from afib_detect.pipeline import FeatureStore, load_config, make_lgbm, noisy_signal
from afib_detect.qrs import bandpass

SUBDIR = "features_ec57_v2"
NB = len(FEATURE_NAMES) + 2 + len(B.WINDOW_FEATURES)        # 26 v1 base features + 9 beat-class features
BC_SPEC = Path("results/beatclass/model.json")
OUT = Path("results/ec57")
log = logging.getLogger("ec57v2")


def worker(args):
    cfg, db, rec = args
    root = D.data_root(cfg["data_dir"])
    fs, W = cfg["fs"], V1.W
    spec = json.loads(BC_SPEC.read_text())
    bc = B.classifier_for(spec, db, rec)
    z = dict(np.load(root / "cache" / V1.SUBDIR / f"{db}_{rec}.npz"))
    r = D.load_record(db, rec, root, fs)
    st = z[f"w{W}_starts"]
    w = int(W * fs)
    out = {k: z[k] for k in ("meta", "qrs", f"w{W}_starts", f"w{W}_y", f"w{W}_keep", f"w{W}_frac")}
    out[f"w{W}_valid"] = np.array([not np.any(r.labels[s:s + w] == D.UNKNOWN) for s in st])
    beats, types = cached_ptd(f"{db}_{rec}", r.signal, fs, root)
    cls = bc.predict(bandpass(r.signal, fs), beats, types, fs)
    out[f"w{W}_X_ptd"] = np.hstack([z[f"w{W}_X_ptd"][:, :NB - 9], B.window_features(beats, cls, st, w, fs)])
    out[f"w{W}_beatclass_counts"] = np.bincount(cls, minlength=3)
    noise = load_noise(root, fs)
    for key in [k for k in z if k.startswith("noisy_") and k.endswith(f"_ptd_w{W}") and not k.startswith("noisy_em_")]:
        _, nt, snr, *_ = key.split("_")
        xn = noisy_signal(r.signal, noise, db, rec, nt, int(snr), fs)
        qn, tn = ptd_detect(xn, fs)
        cn = bc.predict(bandpass(xn, fs), qn, tn, fs)
        out[key] = np.hstack([z[key][:, :NB - 9], B.window_features(qn, cn, st, w, fs)])
    np.savez_compressed(root / "cache" / SUBDIR / f"{db}_{rec}.npz", **out)
    return db, rec


def features(cfg, root, workers):
    (root / "cache" / SUBDIR).mkdir(parents=True, exist_ok=True)
    jobs = [(cfg, db, r) for db, r in V1.train_records(root) if not (root / "cache" / SUBDIR / f"{db}_{r}.npz").exists()]
    log.info("v2 features for %d records", len(jobs))
    with ProcessPoolExecutor(workers) as ex:
        for db, rec in ex.map(worker, jobs):
            log.info("done %s/%s", db, rec)


def recontext(fs_: FeatureStore, W: int, ks):
    for m in fs_.recs:
        z = m["z"]
        for key in list(z):
            if key.endswith(f"_ptd_w{W}") or key == f"w{W}_X_ptd":
                base = z[key][:, :NB]
                z[key] = np.hstack([base] + [add_context(base, k)[:, NB:] for k in ks])


_V1_STATS = V1.window_episode_stats
_V1_VIEWS = V1.record_views


def record_views(fs_, subjects):
    """v1 record views plus a per-window flag: True when the window has a reference rhythm annotation."""
    views = _V1_VIEWS(fs_, subjects)
    valid = {m["subject"]: m["z"][f"w{V1.W}_valid"] for m in fs_.recs}
    for v in views:
        v["valid"] = valid[v["rid"]]
    return views


def window_episode_stats(recs, ys):
    """v1 statistic, but windows without a reference rhythm annotation take the reference value (neutral)."""
    ys2 = []
    for r, y in zip(recs, ys):
        y = np.asarray(y, bool).copy()
        inv = ~r["valid"]
        y[inv] = (r["frac"] >= 0.5)[inv]
        ys2.append(y)
    return _V1_STATS(recs, ys2)


def train(cfg, root):
    # reuse v1's CV / tuning / selection code with v2 features and the corrected episode statistic
    V1.window_episode_stats = window_episode_stats
    V1.record_views = record_views
    fs_ = FeatureStore(cfg, SUBDIR)
    have = {(m["db"], m["rec"]) for m in fs_.recs}
    assert have == set(V1.train_records(root)), "v2 feature cache is not exactly the training records"
    recontext(fs_, V1.W, V1.KS)
    subjects = sorted({m["subject"] for m in fs_.recs})
    folds = V1.make_folds(subjects, cfg["cv_folds"], cfg["seed"])
    variants = {aug: V1.cv_variant(cfg, fs_, aug, folds) for aug in (False, True)}
    for v in variants.values():
        log.info("aug=%s CV window acc %.4f | episode %s", v["aug"], v["cv_window"]["accuracy"],
                 {k: round(float(x), 4) for k, x in v["cv_episode"].items()})
    best = max(variants.values(), key=lambda v: v["cv_objective"])
    name = f"E57v2_ptd_bc{'_aug' if best['aug'] else ''}_w{V1.W}_ctx{'-'.join(map(str, V1.KS))}"
    Xtr, ytr, *_ = fs_.table(V1.W, V1.DET, set(subjects), aug=best["aug"])
    m = make_lgbm(cfg).fit(Xtr, ytr)
    mpath = Path("models") / f"{name}.txt"
    m.booster_.save_model(str(mpath))
    op = best["final_operating_point"]
    bc = json.loads(BC_SPEC.read_text())
    spec = dict(name=name, version=2, model_file=str(mpath),
                model_sha256=hashlib.sha256(mpath.read_bytes()).hexdigest(),
                beatdet_sha256=hashlib.sha256(BEATDET_SRC.read_bytes()).hexdigest(),
                beatclass_models={k: v for k, v in bc["models"].items()}, beatclass_thresholds=bc["thresholds"],
                window_s=V1.W, context_scales=V1.KS, detector=V1.DET, fs=cfg["fs"], n_base_features=NB,
                operating_point={k: op[k] for k in ("k", "thr", "min_af", "min_gap")},
                selection="v2: as v1 plus beat-class window features; variant and operating point chosen by "
                          "nested CV on afdb + ltafdb only (unannotated windows neutral in tuning)",
                augmentation_noise=["ma", "bw"], training_databases=list(V1.TRAIN_DBS), training_subjects=subjects,
                beatclass_training_databases=bc["training_databases"],
                beatclass_training_subjects=bc["training_subjects"],
                training_windows=int(len(ytr)),
                feature_names=FEATURE_NAMES + ["frac_pvc", "frac_unknown"] + B.WINDOW_FEATURES,
                cv={str(a): {k: v[k] for k in ("cv_window", "cv_episode", "cv_objective", "fold_operating_points")}
                    for a, v in variants.items()})
    (OUT / "model_v2.json").write_text(json.dumps(_jsonable(spec), indent=1))
    log.info("frozen v2 model %s, operating point %s", name, spec["operating_point"])
    return spec


# ----------------------------------------------------------------------------- EC57 test of the frozen v2 device
SYM = np.array(["N", "S", "V"])
ANN_DIR = OUT / "annotations_v2"


def run_device(args) -> dict:
    """The frozen v2 device on one EC57 record: beats -> beat classes -> AF; writes labelled .ec57 annotations."""
    spec, bcspec, db, rec, root = args
    import lightgbm as lgb
    from afib_detect.metrics import smooth_probs
    from afib_detect.pipeline import _det_features
    from afib_detect.windows import window_starts
    from afib_detect import ec57 as E
    fs, W = spec["fs"], spec["window_s"]
    r = D.load_record(db, rec, root, fs)
    beats, types = ptd_detect(r.signal, fs)
    sig = bandpass(r.signal, fs)
    cls = B.BeatClassifier(bcspec).predict(sig, beats, types, fs)
    st = window_starts(len(sig), fs, W)
    w = int(W * fs)
    base = np.hstack([_det_features(sig, beats, types, fs, [W], None, 0.5, 0)[W],
                      B.window_features(beats, cls, st, w, fs)])
    X = np.hstack([base] + [add_context(base, k)[:, NB:] for k in spec["context_scales"]])
    p = lgb.Booster(model_file=spec["model_file"]).predict(X)
    op = spec["operating_point"]
    yhat = E.postprocess(smooth_probs(p, np.zeros(len(p)), st, op["k"]) >= op["thr"], op["min_af"], op["min_gap"])
    to0 = lambda q: np.round(np.asarray(q) * r.fs_orig / fs).astype(np.int64)
    mask0 = E.window_mask(yhat, to0(st), r.n_orig)
    beats0 = np.clip(to0(beats), 0, r.n_orig - 1)
    E.write_test_annotations_classes(ANN_DIR / db, rec, r.fs_orig, beats0, SYM[cls], mask0)
    base_path = str(ANN_DIR / db / rec)
    s = E.score_record(db, rec, root, base_path)
    s.update({k: v for k, v in E.score_record_classes(db, rec, root, base_path).items() if k not in ("db", "rec")})
    s["device_class_counts"] = np.bincount(cls, minlength=3).tolist()
    return s


def test(cfg, root, workers) -> dict:
    from afib_detect import ec57 as E
    spec = json.loads((OUT / "model_v2.json").read_text())
    bcspec = json.loads(BC_SPEC.read_text())
    assert hashlib.sha256(Path(spec["model_file"]).read_bytes()).hexdigest() == spec["model_sha256"]
    assert hashlib.sha256(BEATDET_SRC.read_bytes()).hexdigest() == spec["beatdet_sha256"]
    for c, m in bcspec["models"].items():
        assert hashlib.sha256(Path(m["file"]).read_bytes()).hexdigest() == spec["beatclass_models"][c]["sha256"]
    recs = E.ec57_records(root, include_paced=True)
    train_subj = set(spec["training_subjects"]) | set(spec["beatclass_training_subjects"])
    leaked = {E.source_subject(db, r) for db, r in recs} & train_subj
    assert not leaked, f"EC57 test subjects used in training: {leaked}"
    with ProcessPoolExecutor(workers) as ex:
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
    (OUT / "ec57_results_v2.json").write_text(json.dumps(_jsonable(res), indent=1))
    write_report_v2(spec, bcspec, res)
    return res


def _pc(v, nd=1):
    return V1._p(v, nd)


def write_report_v2(spec, bcspec, res):
    doc = Path("docs/regulatory/EC57_REPORT_v2.md")
    V1.DOC = doc
    V1.write_report(spec, res)                        # AF, QRS, heart-rate, paced sections as in v1
    text = doc.read_text()
    text = text.replace("# EC57 evaluation report: AF detection algorithm",
                        "# EC57 evaluation report v2: AF detection with beat-by-beat classification (N / S / V)")
    text = text.replace("Generated by `scripts/train_ec57.py`", "Generated by `scripts/train_ec57_v2.py`")
    text = text.replace(
        "* Claims evaluated: AF detection (Table 2), QRS detection and heart rate (Table 1). The device outputs no "
        "beat classes (every detected beat is written as 'N'); the VEB and ventricular-run items of Table 1 are "
        "discussed under *Table 1 status* below.",
        f"* Beat classifier (N / S / V): trained and tuned on {', '.join(bcspec['training_databases'])} only "
        f"({len(bcspec['training_subjects'])} subjects; INCART grouped by patient). Bundle-branch-block beats are "
        "reported as N (AAMI class N); no separate LBBB / RBBB claim.\n"
        "* **Version history (disclosed):** this v2 device was designed after the v1 EC57 results "
        "(`EC57_REPORT.md`) had been seen. All v2 changes were developed and selected on training data only, but "
        "the test set is no longer untouched; FDA may expect confirmation on data not used before.\n"
        "* Claims evaluated: AF detection (Table 2), QRS detection, heart rate, VEB detection and ventricular runs "
        "(Table 1). SVEB statistics are reported for information only: S classes are used inside the AF "
        "detector, and whether to claim SVEB detection is undecided (see REGULATORY_GAPS.md).")
    L = ["## Beat classification (EC57 4.3, 4.4; Tables 1 and 2)\n"]
    for name, db in (("MIT-BIH (44 records)", "mitdb"), ("NST (12 records)", "nstdb")):
        s = res["summary"]["MIT-BIH" if db == "mitdb" else "NST"]
        rows = [r for r in res["records"] if r["db"] == db and not r["paced"]]
        L.append(f"### {name}\n")
        L.append("| Record | VEB Se | VEB +P | VEB FPR | SVEB Se | SVEB +P | SVEB FPR | Ref V | Ref S |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            b = r["beat_class"]
            L.append(f"| {r['rec']} | {_pc(b['veb_se'])} | {_pc(b['veb_ppv'])} | {_pc(b['veb_fpr'], 2)} | "
                     f"{_pc(b['sveb_se'])} | {_pc(b['sveb_ppv'])} | {_pc(b['sveb_fpr'], 2)} | {b['n_ref_V']} | "
                     f"{b['n_ref_S']} |")
        g, av, ci = s["beat_gross"], s["beat_average"], s["beat_gross_ci95"]
        L.append(f"| **Gross** | {_pc(g['veb_se'])} | {_pc(g['veb_ppv'])} | {_pc(g['veb_fpr'], 2)} | "
                 f"{_pc(g['sveb_se'])} | {_pc(g['sveb_ppv'])} | {_pc(g['sveb_fpr'], 2)} | | |")
        L.append(f"| **Average** | {_pc(av['veb_se'])} | {_pc(av['veb_ppv'])} | {_pc(av['veb_fpr'], 2)} | "
                 f"{_pc(av['sveb_se'])} | {_pc(av['sveb_ppv'])} | {_pc(av['sveb_fpr'], 2)} | | |")
        L.append("")
        L.append("Bootstrap 95 % limits (gross): " + ", ".join(
            f"{k} {_pc(ci[k][0])}–{_pc(ci[k][1])}" for k in ("veb_se", "veb_ppv", "sveb_se", "sveb_ppv")) + ".\n")
        L.append(f"Shutdown: % N+S / V / F missed {_pc(g['pct_ns_missed_shutdown'], 2)} / "
                 f"{_pc(g['pct_v_missed_shutdown'], 2)} / {_pc(g['pct_f_missed_shutdown'], 2)} (device never shuts "
                 "down).\n")
        if db == "mitdb":
            for kind, key in (("Ventricular", "runs_v_gross"), ("Supraventricular", "runs_s_gross")):
                rg = s[key]
                L.append(f"{kind} runs (4.4, gross): couplet Se {_pc(rg['couplet_se'])} +P {_pc(rg['couplet_ppv'])}; "
                         f"short run Se {_pc(rg['short_se'])} +P {_pc(rg['short_ppv'])}; long run Se "
                         f"{_pc(rg['long_se'])} +P {_pc(rg['long_ppv'])}. Reference AF/AFL and VF segments count as "
                         "long runs (4.4.2).\n")
    beat_md = "\n".join(L) + "\n"
    i = text.index("## Table 1 status")
    j = text.index("Computational environment")
    table1 = ("## Table 1 / Table 2 status\n\n"
              "* Reported: QRS Se / +P, RMS heart-rate error, VEB Se / +P / FPR, ventricular couplet / short / long "
              "run Se / +P, shutdown statistics (MIT-BIH; QRS, heart rate and VEB also NST). SVEB and AF (Table 2): "
              "MIT-BIH (SVEB) and MIT-BIH + NST (AF).\n"
              "* Not done: the AHA database part of Table 1 (database not available).\n"
              "* Not claimed: VF, HRV, ST; LBBB / RBBB as separate classes.\n\n")
    doc.write_text(text[:i] + beat_md + table1 + text[j:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["features", "train", "test"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_config("config.yaml")
    root = D.data_root(cfg["data_dir"])
    build()
    if a.stage == "features":
        features(cfg, root, a.workers)
    elif a.stage == "train":
        train(cfg, root)
    else:
        res = test(cfg, root, a.workers)
        for k, v in res["summary"].items():
            log.info("%s AF gross %s | beats %s", k, {x: round(float(y), 4) for x, y in v["af_gross"].items()},
                     {x: round(float(v["beat_gross"][x]), 4) for x in ("veb_se", "veb_ppv", "sveb_se", "sveb_ppv")})


if __name__ == "__main__":
    main()
