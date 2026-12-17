"""Retrain the AF model on our own beat detector (ptd, firmware/beatdet) with the original protocol.

1. Features for every record with ptd beats: clean, plus NSTDB noisy copies exactly as pipeline.record_worker makes
   them (test subjects: every noise type x SNR; development subjects: one random type per SNR, same seeds), cached
   in data/cache/features_ptd/.
2. Model A variants (30-s windows; context k=1, 1-3, 1-3-10; with and without noise augmentation) through
   pipeline.run_gbm: subject-grouped 5-fold CV on development subjects, final fit on all of them, then the
   held-out test set (clean and noisy). Smoothing k and threshold come from the CV folds only.
3. Selection by mean CV accuracy only; test numbers are reported, never used to choose.

Usage: PYTHONPATH=src python scripts/train_ptd.py [--workers 8]
"""
import argparse
import json
import logging
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from afib_detect import data as D
from afib_detect.beatdet import build, cached_ptd, ptd_detect
from afib_detect.experiment import _jsonable, _strip
from afib_detect.features import FEATURE_NAMES, add_context
from afib_detect.noise import load_noise
from afib_detect.pipeline import (FeatureStore, _det_features, all_records, load_config, noise_seed, noisy_signal,
                                  run_gbm, save_record_features)
from afib_detect.qrs import bandpass
from afib_detect.windows import window_labels, window_starts

DET = "ptd"
SUBDIR = "features_ptd"
log = logging.getLogger("train_ptd")


def record_worker(args):
    cfg, db, rec, is_test, wins = args
    root = D.data_root(cfg["data_dir"])
    fs = cfg["fs"]
    r = D.load_record(db, rec, root, fs)
    sig = bandpass(r.signal, fs)
    q, t = cached_ptd(f"{db}_{rec}", r.signal, fs, root)
    res = {"db": db, "rec": rec, "subject": r.subject, "n": len(sig), "fs_orig": r.fs_orig, "n_orig": r.n_orig,
           "ref_beat_ext": r.ref_beat_ext, "win": {}, "qrs": [], "noisy": {}}
    for W in wins:
        st = window_starts(len(sig), fs, W)
        y, keep, frac = window_labels(r.labels, st, int(W * fs), cfg["af_threshold"])
        res["win"][W] = {"starts": st, "y": y, "keep": keep, "frac": frac, "X": {}}
    feats = _det_features(sig, q, t, fs, wins, r.labels, cfg["af_threshold"], cfg["context_k"])
    for W in wins:
        res["win"][W]["X"][DET] = feats[W]
    noise = load_noise(root, fs)
    rng = np.random.default_rng(noise_seed(db, rec, "aug"))      # identical draw sequence to record_worker
    for snr in cfg["noise"]["snrs_db"]:
        types = cfg["noise"]["types"] if is_test else [cfg["noise"]["types"][rng.integers(len(cfg["noise"]["types"]))]]
        for nt in types:
            xn = noisy_signal(r.signal, noise, db, rec, nt, snr, fs)
            qn, tn = ptd_detect(xn, fs)
            fn = _det_features(bandpass(xn, fs), qn, tn, fs, wins, r.labels, cfg["af_threshold"], cfg["context_k"])
            for W in wins:
                res["noisy"][(nt, snr, DET, W)] = fn[W]
    return res


def recontext(fs_, W, ks):
    """Replace the context columns with medians over each of the +-k neighbouring windows (as scripts/iterate.py)."""
    nb = len(FEATURE_NAMES) + 2
    for m in fs_.recs:
        z = m["z"]
        for key in list(z):
            if key.endswith(f"_{DET}_w{W}") or key == f"w{W}_X_{DET}":
                base = z[key][:, :nb]
                z[key] = np.hstack([base] + [add_context(base, k)[:, nb:] for k in ks])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--windows", default="30")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_config("config.yaml")
    wins = [int(w) for w in a.windows.split(",")]
    root = D.data_root(cfg["data_dir"])
    splits = json.loads(Path("results/splits.json").read_text())
    test = set(splits["test"])
    build()
    cache = root / "cache" / SUBDIR
    cache.mkdir(parents=True, exist_ok=True)
    jobs = [(cfg, db, r, D.subject_id(db, r) in test, wins) for db, r in all_records(root)
            if not (cache / f"{db}_{r}.npz").exists()]
    log.info("computing %s features for %d records", DET, len(jobs))
    with ProcessPoolExecutor(a.workers) as ex:
        for res in ex.map(record_worker, jobs):
            save_record_features(res, cache)
            log.info("features done %s/%s", res["db"], res["rec"])

    out_p = Path("results/ptd_results.json")
    out = json.loads(out_p.read_text()) if out_p.exists() else {}
    for W in wins:
        for ks in ([1], [1, 3], [1, 3, 10]):
            for aug in (False, True):
                name = f"A_{DET}{'_aug' if aug else ''}_w{W}" + ("" if ks == [1] else f"_ctx{'-'.join(map(str, ks))}")
                if name in out:
                    continue
                fs_ = FeatureStore(cfg, SUBDIR)
                recontext(fs_, W, ks)
                r = run_gbm(cfg, fs_, splits, W, DET, aug=aug)
                out[name] = _strip(r)
                log.info("%s CV %.4f +- %.4f | test %.4f", name, r["cv_acc_mean"], r["cv_acc_std"],
                         r["test_clean"]["accuracy"])
                r["model"].booster_.save_model(f"models/{name}.txt")
                with open(f"models/{name}_preds.pkl", "wb") as f:
                    pickle.dump({k: r.get(k) for k in ("oof", "test_pred", "test_noisy_pred", "final_tune")}, f)
                out_p.write_text(json.dumps(_jsonable(out), indent=1))
    best = max(out, key=lambda n: out[n]["cv_acc_mean"])
    out_sel = {"selection": "best ptd model by mean subject-grouped 5-fold CV accuracy (development subjects only)",
               "best": best}
    Path("results/ptd_selection.json").write_text(json.dumps(out_sel, indent=1))
    log.info("selected %s (CV %.4f) -> test %.4f", best, out[best]["cv_acc_mean"], out[best]["test_clean"]["accuracy"])


if __name__ == "__main__":
    main()
