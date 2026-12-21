"""Window-level inference on one record with a saved model, for the Streamlit app.

Features are built with the same functions as training (pipeline._det_features + multi-scale context as in
scripts/iterate.py), so predictions match the held-out test numbers in results/.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import data as D
from .features import FEATURE_NAMES, add_context
from .metrics import binary_metrics, smooth_probs
from .noise import load_noise
from .osea import cached_osea
from .pipeline import TYPED_DETECTORS, _det_features, _detect, noisy_signal
from .qrs import bandpass, cached_xqrs, xqrs_detect
from .windows import window_labels, window_starts

ROOT = Path(__file__).resolve().parents[2]
BEST_MODEL = "A_osea_w30_ctx1-3-10"
FS = 128
AF_THRESHOLD = 0.5
CACHE_VERSION = 1


def data_root() -> Path:
    return Path(os.environ.get("AFIB_DATA_DIR", ROOT / "data"))


def app_models() -> dict[str, str]:
    """Models offered in the app: {name: description}. The ptd model is the CV-selected one, if trained."""
    out = {BEST_MODEL: "OSEA beats (original best, GPL-2 detector)"}
    sel = ROOT / "results" / "ptd_selection.json"
    if sel.exists():
        out[json.loads(sel.read_text())["best"]] = "Our beat detector (ptd, MIT, deployable on MCU)"
    return out


def model_results(name: str) -> dict:
    """CV / test metrics recorded at training time for a model."""
    for f in ("iterations.json", "ptd_results.json"):
        it = ROOT / "results" / f
        if it.exists():
            d = json.loads(it.read_text())
            if name in d:
                return d[name]
    run = ROOT / "results" / "runs" / f"{name}.json"
    return json.loads(run.read_text())


def parse_model_name(name: str) -> dict:
    """A_<det>[_aug]_w<W>[_ctx1-3-10] -> detector, window, context scales."""
    parts = name.split("_")
    W = int(next(p for p in parts if p.startswith("w") and p[1:].isdigit())[1:])
    ctx = next((p for p in parts if p.startswith("ctx")), None)
    ks = [int(k) for k in ctx[3:].split("-")] if ctx else [1]
    return {"det": parts[1], "W": W, "ks": ks, "aug": "_aug" in name}


def model_tuning(name: str) -> dict:
    """Smoothing k and threshold chosen on development CV folds (never on test)."""
    for f in ("iterations.json", "ptd_results.json"):
        it = ROOT / "results" / f
        if it.exists():
            d = json.loads(it.read_text())
            if name in d:
                return d[name]["final_tune"]
    run = ROOT / "results" / "runs" / f"{name}.json"
    if run.exists():
        return json.loads(run.read_text())["final_tune"]
    raise KeyError(f"no tuning found for {name}")


@lru_cache(maxsize=4)
def load_booster(name: str):
    import lightgbm as lgb
    return lgb.Booster(model_file=str(ROOT / "models" / f"{name}.txt"))


@lru_cache(maxsize=1)
def _noise():
    return load_noise(data_root(), FS)


def test_subjects() -> list[str]:
    return json.loads((ROOT / "results" / "splits.json").read_text())["test"]


def all_patients() -> list[dict]:
    """Every record with signal, labelled with its split: test (held-out) or train (development CV fold)."""
    splits = json.loads((ROOT / "results" / "splits.json").read_text())
    test = set(splits["test"])
    fold_of = {s: int(f) for f, ss in splits["folds"].items() for s in ss}
    out = []
    for db in ("afdb", "mitdb"):
        for rec in D.list_records(db, data_root()):
            subj = D.subject_id(db, rec)
            split = "test" if subj in test else "train" if subj in fold_of else "unused"
            out.append({"id": f"{db}/{rec}", "db": db, "rec": rec, "subject": subj, "split": split,
                        "fold": fold_of.get(subj)})
    return out


RHYTHM_NAMES = {"(AFIB": "AF", "(AFL": "Atrial flutter", "(N": "Sinus", "(J": "Junctional", "(B": "Bigeminy",
                "(T": "Trigeminy", "(VT": "Ventricular tachycardia", "(SVTA": "SVT", "(IVR": "Idioventricular",
                "(NOD": "Nodal", "(P": "Paced", "(PREX": "Pre-excitation", "(SBR": "Sinus bradycardia",
                "(BII": "2° heart block", "(VFL": "Ventricular flutter", "(AB": "Atrial bigeminy"}


def record_annotations(db: str, rec: str) -> dict:
    """PhysioNet reference annotations at 128 Hz: beat samples + symbols, rhythm changes + aux text."""
    import wfdb
    base = str(data_root() / db / rec)
    fs0 = float(wfdb.rdheader(base).fs)
    a = wfdb.rdann(base, "atr")
    aux = [x.strip("\x00 ").strip() for x in a.aux_note]
    rh = [(int(round(s * FS / fs0)), x) for s, x in zip(a.sample, aux) if x.startswith("(")]
    if db == "mitdb":
        m = np.array([s in D.BEAT_SYMBOLS for s in a.symbol], dtype=bool)
        bs, sym = a.sample[m], np.array(a.symbol)[m]
    else:
        ext = next((e for e in ("qrsc", "qrs") if Path(f"{base}.{e}").exists()), None)
        b = wfdb.rdann(base, ext) if ext else None
        bs, sym = (b.sample, np.array(b.symbol)) if b else (np.array([], int), np.array([], str))
    return {"beat_s": np.round(bs * FS / fs0).astype(np.int64), "beat_sym": [str(s) for s in sym],
            "rhythm_s": [r[0] for r in rh], "rhythm_aux": [r[1] for r in rh]}


def condition_key(noise: tuple[str, int] | None) -> str:
    return "clean" if noise is None else f"{noise[0]}_{noise[1]}dB"


def record_signal(db: str, rec: str, noise: tuple[str, int] | None = None):
    """(Record, signal at 128 Hz with optional NSTDB noise, band-passed signal)."""
    r = D.load_record(db, rec, data_root(), FS)
    x = r.signal if noise is None else noisy_signal(r.signal, _noise(), db, rec, noise[0], noise[1], FS)
    return r, x, bandpass(x, FS)


def _beats(db, rec, r, x, det, noise):
    """Beat detection exactly as in pipeline.record_worker (clean: cached on the raw signal)."""
    if det == "ref":
        return np.sort(r.ref_beats), None
    key = f"{db}_{rec}"
    if noise is None:
        if det == "ptd":
            from .beatdet import cached_ptd
            return cached_ptd(key, r.signal, FS, data_root())
        if det == "xqrs":
            return np.sort(cached_xqrs(key, r.signal, FS, data_root())), None
        q, t = cached_osea(key, r.signal, FS, data_root())
        o = np.argsort(q)
        return q[o], t[o]
    return _detect(x, FS, det)


def _features(sig, beats, types, det, W, ks):
    base = _det_features(sig, beats, types, FS, [W], None, AF_THRESHOLD, 0)[W]
    nb = len(FEATURE_NAMES) + (2 if det in TYPED_DETECTORS else 0)
    return np.hstack([base] + [add_context(base, k)[:, nb:] for k in ks])


def feature_names(det: str, ks: list[int]) -> list[str]:
    base = FEATURE_NAMES + (["frac_pvc", "frac_unknown"] if det in TYPED_DETECTORS else [])
    return base + [f"{n}@ctx{k}" for k in ks for n in base]


def predict_record(db: str, rec: str, model: str = BEST_MODEL, noise: tuple[str, int] | None = None,
                   use_cache: bool = True) -> dict:
    """Per-window predictions for one record; cached in data/cache/app/<model>/."""
    cpath = data_root() / "cache" / "app" / model / f"{db}_{rec}_{condition_key(noise)}.npz"
    if use_cache and cpath.exists():
        z = np.load(cpath, allow_pickle=False)
        if int(z["version"]) == CACHE_VERSION:
            return {k: z[k] for k in z.files}
    spec = parse_model_name(model)
    tune = model_tuning(model)
    W, det = spec["W"], spec["det"]
    r, x, sig = record_signal(db, rec, noise)
    beats, types = _beats(db, rec, r, x, det, noise)
    X = _features(sig, beats, types, det, W, spec["ks"])
    p = load_booster(model).predict(X)
    st = window_starts(len(sig), FS, W)
    y, keep, frac = window_labels(r.labels, st, int(W * FS), AF_THRESHOLD)
    ps = smooth_probs(p, np.zeros(len(p)), st, tune["k"])
    lab = r.labels
    ch = np.flatnonzero(np.diff(lab)) + 1
    seg_start = np.r_[0, ch]
    out = dict(version=np.int64(CACHE_VERSION), starts=st, y=y, keep=keep, frac=frac, X=X.astype(np.float32),
               p_raw=p, p=ps, thr=np.float64(tune["thr"]), k=np.int64(tune["k"]), W=np.int64(W),
               beats=np.asarray(beats, dtype=np.int64),
               types=np.asarray(types if types is not None else np.ones(len(beats)), dtype=np.int64),
               ref_beats=np.asarray(r.ref_beats, dtype=np.int64), n=np.int64(len(sig)),
               seg_start=seg_start, seg_end=np.r_[ch, len(lab)], seg_lab=lab[seg_start].astype(np.int64))
    cpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cpath, **out)
    return out


def record_metrics(res: dict, thr: float | None = None) -> dict:
    keep = res["keep"].astype(bool)
    if keep.sum() == 0:
        return {"n": 0}
    return binary_metrics(res["y"][keep].astype(int), res["p"][keep], float(res["thr"]) if thr is None else thr)
