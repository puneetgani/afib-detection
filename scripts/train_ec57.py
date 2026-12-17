"""Train the AF model for the EC57 evaluation and run the complete EC57 test.

Data separation (the point of this script):
  * Training / tuning: afdb (23 records) + ltafdb (84 records) ONLY.
  * EC57 test: all 44 non-paced MIT-BIH records + the 12 NST records (ANSI/AAMI EC57 3.2.5). None of these,
    nor any other MIT-BIH record, is used for training, model selection or tuning.

Steps
  1. Features (our beat detector "ptd" + RR/P-wave features, 30-s windows) for every training record, clean plus
     one NSTDB noise copy per SNR (augmentation), cached in data/cache/features_ec57/.
  2. Subject-grouped 5-fold CV on the training records for two variants (with / without noise augmentation).
     For each held-out fold, the operating point (smoothing k, threshold, minimum AF-episode length, minimum
     gap) is tuned on the other folds' out-of-fold predictions only (nested), so the CV numbers are honest.
  3. Variant selected by the CV objective; final model fit on all training records, operating point tuned on
     all out-of-fold predictions. The model and its operating point are then frozen (results/ec57/model.json).
  4. Device run on each EC57 record, start to end without interruption (4.1): resample to 128 Hz -> beat
     detection -> features -> model -> post-processing; output written as WFDB annotation files (4.2) and
     scored with afib_detect.ec57 (learning period, beat-by-beat, heart rate, AF episodes / duration).
  5. Report: results/ec57/ec57_results.json and docs/regulatory/EC57_REPORT.md.

Usage: PYTHONPATH=src:scripts python scripts/train_ec57.py [--workers 6] [--stage all|features|train|test]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from afib_detect import data as D
from afib_detect import ec57 as E
from afib_detect.beatdet import SRC as BEATDET_SRC, build, ptd_detect
from afib_detect.experiment import _jsonable
from afib_detect.features import FEATURE_NAMES
from afib_detect.inference import _features
from afib_detect.metrics import best_threshold, binary_metrics, smooth_probs
from afib_detect.pipeline import FeatureStore, load_config, make_lgbm, save_record_features
from afib_detect.qrs import bandpass
from afib_detect.windows import window_starts
from train_ptd import record_worker, recontext

DET, W, KS = "ptd", 30, [1, 3, 10]
SUBDIR = "features_ec57"
TRAIN_DBS = ("afdb", "ltafdb")
OUT = Path("results/ec57")
DOC = Path("docs/regulatory/EC57_REPORT.md")
MIN_AF_GRID = [1, 2, 3, 4, 6]          # windows of 30 s
MIN_GAP_GRID = [0, 1, 2, 3]
log = logging.getLogger("ec57")


# ----------------------------------------------------------------------------- 1. features
def train_records(root: Path, dbs=TRAIN_DBS) -> list[tuple[str, str]]:
    return [(db, r) for db in dbs for r in D.list_records(db, root)]


def features(cfg, root, workers, dbs=TRAIN_DBS):
    cache = root / "cache" / SUBDIR
    cache.mkdir(parents=True, exist_ok=True)
    jobs = [(cfg, db, r, False, [W]) for db, r in train_records(root, dbs)
            if not (cache / f"{db}_{r}.npz").exists()]
    log.info("features for %d training records", len(jobs))
    with ProcessPoolExecutor(workers) as ex:
        for res in ex.map(record_worker, jobs):
            save_record_features(res, cache)
            log.info("features done %s/%s", res["db"], res["rec"])


# ----------------------------------------------------------------------------- 2. CV
def make_folds(subjects: list[str], k: int, seed: int) -> list[set[str]]:
    rng = np.random.default_rng(seed)
    folds = [set() for _ in range(k)]
    for db in TRAIN_DBS:                                   # stratified by database
        ss = list(rng.permutation(sorted(s for s in subjects if s.startswith(db + "/"))))
        for j, s in enumerate(ss):
            folds[j % k].add(s)
    return folds


def record_views(fs_: FeatureStore, subjects: set[str]) -> list[dict]:
    out = []
    for m in fs_.recs:
        if m["subject"] in subjects:
            z = m["z"]
            out.append(dict(rid=m["subject"], X=z[f"w{W}_X_{DET}"], y=z[f"w{W}_y"].astype(int),
                            keep=z[f"w{W}_keep"].astype(bool), frac=z[f"w{W}_frac"], st=z[f"w{W}_starts"]))
    return out


def window_episode_stats(recs: list[dict], ys: list[np.ndarray]) -> dict:
    """EC57-style gross AF statistics on the 30-s window grid (reference AF = window >= 50 % AFIB)."""
    tps = ref_e = tpp = test_e = inter = ref_n = test_n = 0
    for r, y in zip(recs, ys):
        a = E.af_compare(r["frac"] >= 0.5, np.asarray(y, bool), 1.0, 0)
        tps += a["TPs"]; ref_e += a["ref_episodes"]; tpp += a["TPp"]; test_e += a["test_episodes"]
        inter += a["overlap_s"]; ref_n += a["ref_af_s"]; test_n += a["test_af_s"]
    f = lambda a, b: a / b if b else np.nan
    return dict(ep_se=f(tps, ref_e), ep_ppv=f(tpp, test_e), dur_se=f(inter, ref_n), dur_ppv=f(inter, test_n),
                ref_episodes=ref_e, test_episodes=test_e)


def objective(s: dict) -> float:
    return float(np.nanmean([s["ep_se"], s["ep_ppv"], s["dur_se"], s["dur_ppv"]]))


def tune(recs: list[dict], kgrid) -> dict:
    """Operating point on out-of-fold predictions: (k, thr) by window accuracy, then (min_af, min_gap) by the
    mean of gross episode Se/+P and duration Se/+P."""
    best = None
    for k in kgrid:
        ps = [smooth_probs(r["p"], np.zeros(len(r["p"])), r["st"], k) for r in recs]
        pk = np.concatenate([p[r["keep"]] for p, r in zip(ps, recs)])
        yk = np.concatenate([r["y"][r["keep"]] for r in recs])
        thr = best_threshold(yk, pk)
        acc = float(np.mean((pk >= thr) == yk))
        if best is None or acc > best["val_acc"]:
            best = dict(k=k, thr=thr, val_acc=acc, ps=ps)
    ps = best.pop("ps")
    scores = []
    for a in MIN_AF_GRID:
        for g in MIN_GAP_GRID:
            ys = [E.postprocess(p >= best["thr"], a, g) for p in ps]
            s = window_episode_stats(recs, ys)
            scores.append((objective(s), -a - g, a, g, s))        # ties -> least post-processing
    sc = max(scores, key=lambda x: (x[0], x[1]))
    best.update(min_af=sc[2], min_gap=sc[3], val_objective=sc[0], val_episode_stats=sc[4])
    return best


def apply_op(recs, op):
    out = []
    for r in recs:
        ps = smooth_probs(r["p"], np.zeros(len(r["p"])), r["st"], op["k"])
        out.append((ps, E.postprocess(ps >= op["thr"], op["min_af"], op["min_gap"])))
    return out


def cv_variant(cfg, fs_, aug: bool, folds) -> dict:
    dev = set().union(*folds)
    oof = []
    for f, fsub in enumerate(folds):
        Xtr, ytr, *_ = fs_.table(W, DET, dev - fsub, aug=aug)
        m = make_lgbm(cfg).fit(Xtr, ytr)
        for r in record_views(fs_, fsub):
            r["p"], r["fold"] = m.predict_proba(r["X"])[:, 1], f
            oof.append(r)
        log.info("aug=%s fold %d done", aug, f)
    # nested: each fold scored with the operating point tuned on the other folds
    pooled_p, pooled_y, recs_all, ys_all, per_fold = [], [], [], [], []
    for f in range(len(folds)):
        op = tune([r for r in oof if r["fold"] != f], cfg["smooth_k_grid"])
        held = [r for r in oof if r["fold"] == f]
        for r, (ps, y) in zip(held, apply_op(held, op)):
            pooled_p.append(ps[r["keep"]] - op["thr"] + 0.5); pooled_y.append(r["y"][r["keep"]])
            recs_all.append(r); ys_all.append(y)
        per_fold.append({k: v for k, v in op.items() if k != "val_episode_stats"})
    window = binary_metrics(np.concatenate(pooled_y), np.clip(np.concatenate(pooled_p), 0, 1), 0.5)
    episode = window_episode_stats(recs_all, ys_all)
    final_op = tune(oof, cfg["smooth_k_grid"])
    return dict(aug=aug, cv_window=window, cv_episode=episode, cv_objective=objective(episode),
                fold_operating_points=per_fold, final_operating_point=final_op)


def check_training_cache(fs_: FeatureStore, root: Path) -> None:
    """Every cached feature file is a training record, and every training record is present."""
    have = {(m["db"], m["rec"]) for m in fs_.recs}
    want = set(train_records(root))
    assert all(db in TRAIN_DBS for db, _ in have), f"non-training records in the cache: {sorted(have - want)}"
    assert have == want, f"training features incomplete: {len(want - have)} records missing"


def drop_em_noise(fs_: FeatureStore) -> int:
    """Remove the em (electrode-motion) augmentation copies: the NST test records are made from the same em
    recording, so training on it would expose the model to the test noise waveform."""
    n = 0
    for m in fs_.recs:
        for key in [k for k in m["z"] if k.startswith("noisy_em_")]:
            del m["z"][key]
            n += 1
    return n


def train(cfg, root) -> dict:
    fs_ = FeatureStore(cfg, SUBDIR)
    check_training_cache(fs_, root)
    log.info("dropped %d em-noise augmentation copies", drop_em_noise(fs_))
    recontext(fs_, W, KS)
    subjects = sorted({m["subject"] for m in fs_.recs})
    folds = make_folds(subjects, cfg["cv_folds"], cfg["seed"])
    variants = {aug: cv_variant(cfg, fs_, aug, folds) for aug in (False, True)}
    for v in variants.values():
        log.info("aug=%s CV window acc %.4f | episode %s", v["aug"], v["cv_window"]["accuracy"],
                 {k: round(x, 4) for k, x in v["cv_episode"].items() if isinstance(x, float)})
    best = max(variants.values(), key=lambda v: v["cv_objective"])
    name = f"E57_{DET}{'_aug' if best['aug'] else ''}_w{W}_ctx{'-'.join(map(str, KS))}"
    Xtr, ytr, *_ = fs_.table(W, DET, set(subjects), aug=best["aug"])
    m = make_lgbm(cfg).fit(Xtr, ytr)
    mpath = Path("models") / f"{name}.txt"
    m.booster_.save_model(str(mpath))
    op = best["final_operating_point"]
    spec = dict(name=name, model_file=str(mpath), model_sha256=hashlib.sha256(mpath.read_bytes()).hexdigest(),
                beatdet_sha256=hashlib.sha256(BEATDET_SRC.read_bytes()).hexdigest(),
                window_s=W, context_scales=KS, detector=DET, fs=cfg["fs"],
                operating_point={k: op[k] for k in ("k", "thr", "min_af", "min_gap")},
                selection="noise-augmentation variant and operating point chosen by nested CV (mean of gross AF "
                          "episode Se/+P and duration Se/+P) on afdb + ltafdb only. Fixed before this evaluation, "
                          "with MIT-BIH involvement (see EC57_DISCLOSURES.md): beat-detector tunables, feature "
                          "set, 30-s window, context scales 1/3/10 and LightGBM hyperparameters",
                augmentation_noise=["ma", "bw"],
                training_databases=list(TRAIN_DBS), training_subjects=subjects,
                training_windows=int(len(ytr)), feature_names=FEATURE_NAMES + ["frac_pvc", "frac_unknown"],
                cv={str(a): {k: v[k] for k in ("cv_window", "cv_episode", "cv_objective", "fold_operating_points")}
                    for a, v in variants.items()})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "model.json").write_text(json.dumps(_jsonable(spec), indent=1))
    log.info("frozen model %s, operating point %s", name, spec["operating_point"])
    return spec


# ----------------------------------------------------------------------------- 4. device run + scoring
def run_device(args) -> dict:
    """The device under test on one EC57 record (frozen model + operating point); writes .ec57 annotations."""
    spec, db, rec, root = args
    import lightgbm as lgb
    fs = spec["fs"]
    r = D.load_record(db, rec, root, fs)                 # first channel, resampled to 128 Hz (disclosed)
    beats, types = ptd_detect(r.signal, fs)              # the firmware C code, streamed start to end
    sig = bandpass(r.signal, fs)
    X = _features(sig, beats, types, DET, W, spec["context_scales"])
    p = lgb.Booster(model_file=spec["model_file"]).predict(X)
    st = window_starts(len(sig), fs, W)
    op = spec["operating_point"]
    ps = smooth_probs(p, np.zeros(len(p)), st, op["k"])
    yhat = E.postprocess(ps >= op["thr"], op["min_af"], op["min_gap"])
    # back to the record's own sample numbers (4.2: annotations share the reference file's time base)
    to0 = lambda q: np.round(np.asarray(q) * r.fs_orig / fs).astype(np.int64)
    mask0 = E.window_mask(yhat, to0(st), r.n_orig)
    beats0 = np.clip(to0(beats), 0, r.n_orig - 1)
    E.write_test_annotations(OUT / "annotations" / db, rec, r.fs_orig, beats0, mask0)
    return E.score_record(db, rec, root, str(OUT / "annotations" / db / rec))


def _delay_stats(rows):
    d = [x for r in rows for x in r["af"]["detection_delays_s"]]
    if not d:
        return dict(n=0)
    return dict(n=len(d), median=float(np.median(d)), p90=float(np.percentile(d, 90)), max=float(np.max(d)))


def test(cfg, root, workers) -> dict:
    spec = json.loads((OUT / "model.json").read_text())
    assert hashlib.sha256(Path(spec["model_file"]).read_bytes()).hexdigest() == spec["model_sha256"], \
        "model file changed after it was frozen"
    assert hashlib.sha256(BEATDET_SRC.read_bytes()).hexdigest() == spec["beatdet_sha256"], \
        "beat detector source changed after the model was frozen"
    recs = E.ec57_records(root, include_paced=True)
    train_dbs = {s.split("/")[0] for s in spec["training_subjects"]}
    assert train_dbs <= set(TRAIN_DBS), f"unexpected training databases {train_dbs}"
    leaked = {E.source_subject(db, r) for db, r in recs} & set(spec["training_subjects"])
    assert not leaked, f"EC57 test subjects used in training: {leaked}"
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(run_device, [(spec, db, r, root) for db, r in recs]))
    for x in rows:
        x["paced"] = x["db"] == "mitdb" and x["rec"] in D.MITDB_PACED
    res = dict(model=spec["name"], operating_point=spec["operating_point"], records=rows, summary={})
    for name, sel in (("MIT-BIH", "mitdb"), ("NST", "nstdb")):
        rr = [x for x in rows if x["db"] == sel and not x["paced"]]       # 3.1.2: aggregates exclude paced
        res["summary"][name] = dict(
            n_records=len(rr),
            qrs_gross=E.gross_qrs(rr), qrs_average=E.average_qrs(rr), qrs_gross_ci95=E.bootstrap_ci(rr, E.gross_qrs),
            af_gross=E.gross_af(rr), af_average=E.average_af(rr), af_gross_ci95=E.bootstrap_ci(rr, E.gross_af),
            afib_only_gross=E.gross_af(rr, "afib_only"), afib_only_average=E.average_af(rr, "afib_only"),
            detection_delay_s=_delay_stats(rr), false_af_episodes=sum(x["af"]["FP"] for x in rr))
    (OUT / "ec57_results.json").write_text(json.dumps(_jsonable(res), indent=1))
    write_report(spec, res)
    return res


# ----------------------------------------------------------------------------- 5. report
def _p(v, nd=2):
    return "–" if v is None or not np.isfinite(v) else f"{100 * v:.{nd}f}"


def _mmss(s):
    return f"{int(s // 60)}:{s % 60:04.1f}"


def _qrs_table(rows) -> str:
    L = ["| Record | QTP | QFN | QFP | QRS Se | QRS +P | Mean ref HR (bpm) | RMS HR error (bpm) | "
         "RMS HR error (% of mean ref HR) | HR windows missing | % beats missed in shutdown | Shutdown time |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda v: "–" if v is None or not np.isfinite(v) else f"{v:.2f}"
    for r in rows:
        L.append(f"| {r['rec']} | {r['QTP']} | {r['QFN']} | {r['QFP']} | {_p(r['qrs_se'])} | {_p(r['qrs_ppv'])} | "
                 f"{f(r['hr_ref_mean'])} | {f(r['hr_rms_bpm'])} | {f(r['hr_rms_pct'])} | {r['hr_device_missing']} | "
                 f"{_p(r['pct_beats_missed_shutdown'])} | 00:00 |")
    return "\n".join(L)


def write_report(spec, res):
    L = []
    a = L.append
    a("# EC57 evaluation report: AF detection algorithm\n")
    a("Generated by `scripts/train_ec57.py` (do not edit by hand). Protocol: ANSI/AAMI EC57:2012/(R)2020, as "
      "implemented in `src/afib_detect/ec57.py` and disclosed in `docs/regulatory/EC57_DISCLOSURES.md`.\n")
    a(f"* Device under test: model `{spec['name']}` (sha256 `{spec['model_sha256'][:16]}…`), beat detector "
      f"`firmware/beatdet/beatdet.c` (sha256 `{spec['beatdet_sha256'][:16]}…`).")
    op = spec["operating_point"]
    a(f"* Frozen operating point: smoothing ±{op['k']} windows, threshold {op['thr']:.2f}, minimum AF episode "
      f"{op['min_af']} × {spec['window_s']} s, gaps shorter than {op['min_gap']} × {spec['window_s']} s filled.")
    a(f"* Model weights, noise-augmentation choice and operating point: trained and tuned on "
      f"{', '.join(spec['training_databases'])} only ({len(spec['training_subjects'])} records); augmentation "
      "noise ma and bw only (em, the NST noise source, excluded). No MIT-BIH or NST signal or label was used to "
      "fit the model or set the operating point.")
    a("* **Design history (disclosed):** the beat-detector tunables, the feature set, the 30-s window, the context "
      "scales and the LightGBM hyperparameters were fixed earlier in development, in experiments that used MIT-BIH "
      "records (see EC57_DISCLOSURES.md). These results are therefore not a fully independent test of those "
      "design choices.")
    a("* Claims evaluated: AF detection (Table 2), QRS detection and heart rate (Table 1). The device outputs no "
      "beat classes (every detected beat is written as 'N'); the VEB and ventricular-run items of Table 1 are "
      "discussed under *Table 1 status* below.\n")
    for title, sel, db in (("MIT-BIH Arrhythmia Database (44 records, paced records 102/104/107/217 excluded)",
                            "MIT-BIH", "mitdb"), ("NST Database (12 records; bw, em, ma excluded)", "NST", "nstdb")):
        s = res["summary"][sel]
        rows = [r for r in res["records"] if r["db"] == db and not r["paced"]]
        a(f"## {title}\n")
        a("### AF detection (EC57 4.5, Table 2; reference AF = atrial fibrillation or flutter)\n")
        a("| Record | TPs | FN | TPp | FP | ESe | E+P | DSe | D+P | Ref AF (m:s) | Test AF (m:s) |")
        a("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            f = r["af"]
            a(f"| {r['rec']} | {f['TPs']} | {f['FN']} | {f['TPp']} | {f['FP']} | {_p(f['ep_se'], 0)} | "
              f"{_p(f['ep_ppv'], 0)} | {_p(f['dur_se'], 0)} | {_p(f['dur_ppv'], 0)} | {_mmss(f['ref_af_s'])} | "
              f"{_mmss(f['test_af_s'])} |")
        g, av, ci = s["af_gross"], s["af_average"], s["af_gross_ci95"]
        sm = lambda k: sum(r["af"][k] for r in rows)
        a(f"| **Sum** | {sm('TPs')} | {sm('FN')} | {sm('TPp')} | {sm('FP')} | | | | | "
          f"{_mmss(sm('ref_af_s'))} | {_mmss(sm('test_af_s'))} |")
        a(f"| **Gross** | | | | | {_p(g['ep_se'], 1)} | {_p(g['ep_ppv'], 1)} | {_p(g['dur_se'], 1)} | "
          f"{_p(g['dur_ppv'], 1)} | | |")
        a(f"| **Average** | | | | | {_p(av['ep_se'], 1)} | {_p(av['ep_ppv'], 1)} | {_p(av['dur_se'], 1)} | "
          f"{_p(av['dur_ppv'], 1)} | | |")
        a("")
        a("Record-level bootstrap 95 % limits of the gross statistics: " + ", ".join(
            f"{k} {_p(v[0], 1)}–{_p(v[1], 1)}" for k, v in ci.items()) + ".\n")
        ao, aa = s["afib_only_gross"], s["afib_only_average"]
        a(f"Supplementary, reference AF = atrial fibrillation only: gross ESe {_p(ao['ep_se'], 1)}, E+P "
          f"{_p(ao['ep_ppv'], 1)}, DSe {_p(ao['dur_se'], 1)}, D+P {_p(ao['dur_ppv'], 1)}; average ESe "
          f"{_p(aa['ep_se'], 1)}, E+P {_p(aa['ep_ppv'], 1)}, DSe {_p(aa['dur_se'], 1)}, D+P {_p(aa['dur_ppv'], 1)}.\n")
        d = s["detection_delay_s"]
        if d.get("n"):
            a(f"AF time to detection (onset of a detected reference episode to the first device AF sample, "
              f"{d['n']} episodes): median {d['median']:.0f} s, 90th percentile {d['p90']:.0f} s, maximum "
              f"{d['max']:.0f} s. Per record (s): " + "; ".join(
                  f"{r['rec']}: {', '.join(f'{x:.0f}' for x in r['af']['detection_delays_s'])}"
                  for r in rows if r["af"]["detection_delays_s"]) + ".\n")
        fps = [(r["rec"], e) for r in rows for e in r["af"]["false_af_episodes"]]
        a(f"False AF report ({len(fps)} device AF episodes with no reference AF overlap):\n")
        if fps:
            a("| Record | Start (m:s) | Stop (m:s) | Duration (s) |")
            a("|---|---|---|---|")
            for rec, (b, e) in fps:
                a(f"| {rec} | {_mmss(b)} | {_mmss(e)} | {e - b:.0f} |")
        else:
            a("None.")
        a("")
        a("### QRS detection, heart rate and shutdown (EC57 4.3, Table 1)\n")
        a(_qrs_table(rows))
        q, qa, qc = s["qrs_gross"], s["qrs_average"], s["qrs_gross_ci95"]
        a(f"| **Gross** | {sum(r['QTP'] for r in rows)} | {sum(r['QFN'] for r in rows)} | "
          f"{sum(r['QFP'] for r in rows)} | {_p(q['qrs_se'])} | {_p(q['qrs_ppv'])} | | {q['hr_rms_bpm']:.2f} | | "
          f"{sum(r['hr_device_missing'] for r in rows)} | {_p(q['pct_beats_missed_shutdown'])} | 00:00 |")
        a(f"| **Average** | | | | {_p(qa['qrs_se'])} | {_p(qa['qrs_ppv'])} | | | {qa['hr_rms_pct']:.2f} | | | |")
        a("")
        a("Heart rate: device and reference both = 60 / mean RR of the beats in each 30-s window of the test period. "
          "'HR windows missing' = windows where the reference has a heart rate but the device detected too few "
          "beats to produce one; these are not in the RMS error and are reported here instead.\n")
        a(f"Bootstrap 95 % limits: QRS Se {_p(qc['qrs_se'][0])}–{_p(qc['qrs_se'][1])}, QRS +P "
          f"{_p(qc['qrs_ppv'][0])}–{_p(qc['qrs_ppv'][1])}.\n")
    paced = [r for r in res["records"] if r["paced"]]
    if paced:
        a("## Paced MIT-BIH records (3.1.2: reported per record, excluded from every aggregate)\n")
        a("The device has no pace-artifact detection or enhancement hardware, so EC57 3.1.2 requires these records "
          "to be reported. The device is not intended for paced patients.\n")
        a("| Record | TPs | FN | TPp | FP | DSe | D+P | Test AF (m:s) |")
        a("|---|---|---|---|---|---|---|---|")
        for r in paced:
            f = r["af"]
            a(f"| {r['rec']} | {f['TPs']} | {f['FN']} | {f['TPp']} | {f['FP']} | {_p(f['dur_se'], 0)} | "
              f"{_p(f['dur_ppv'], 0)} | {_mmss(f['test_af_s'])} |")
        a("")
        a(_qrs_table(paced))
        a("")
    a("## Table 1 status\n")
    a("* Reported above: QRS Se / +P, RMS heart-rate error, % beats missed during shutdown, total shutdown time "
      "(MIT-BIH and NST).")
    a("* % N, % V and % F missed during shutdown: 0 for every record. The device never shuts down, so no reference "
      "beat is paired with an X pseudo-beat inside a device shutdown segment.")
    a("* **Not reported: VEB Se / +P / FPR and ventricular couplet / short-run / long-run Se / +P.** Table 1 lists "
      "them for all arrhythmia algorithms. The device outputs no beat classes, so these statistics are undefined "
      "for it (VEB Se would be 0 by construction). Whether FDA accepts this for an AF-only claim must be settled "
      "in a Pre-Submission. See `docs/regulatory/REGULATORY_GAPS.md`.")
    a("* Not done: the AHA database part of Table 1 (database not available).")
    a("* Not claimed: SVEB, VF, HRV, ST (Table 2).\n")
    a(f"Computational environment: Python {platform.python_version()} on {platform.platform()}; "
      "see EC57_DISCLOSURES.md for library versions.")
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--stage", default="all", choices=["all", "features", "train", "test"])
    ap.add_argument("--dbs", default=",".join(TRAIN_DBS), help="features stage only: subset of training dbs")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_config("config.yaml")
    root = D.data_root(cfg["data_dir"])
    build()
    if a.stage in ("all", "features"):
        dbs = tuple(a.dbs.split(","))
        assert set(dbs) <= set(TRAIN_DBS), "features are only computed for the training databases"
        features(cfg, root, a.workers, dbs)
    if a.stage in ("all", "train"):
        train(cfg, root)
    if a.stage in ("all", "test"):
        res = test(cfg, root, a.workers)
        for k, v in res["summary"].items():
            log.info("%s AF gross %s | QRS gross %s", k, {x: round(y, 4) for x, y in v["af_gross"].items()},
                     {x: round(y, 4) for x, y in v["qrs_gross"].items()})


if __name__ == "__main__":
    main()
