"""WFDB-based evaluation.

1. QRS detection: wfdb.processing.compare_annotations (Comparitor) of XQRS beats vs reference beats, 150 ms window.
2. AF rhythm: predictions are written as WFDB annotation files with wfdb.wrann ('+' rhythm annotations,
   aux_note '(AFIB' / '(N' at every change) and compared with the reference .atr rhythm annotations, both read
   back with wfdb.rdann, in the style of ANSI/AAMI EC57 (as implemented by WFDB 'epicmp -A'):
   AF duration sensitivity / positive predictivity, episode sensitivity / positive predictivity and the
   overall time-based accuracy. Optionally runs the WFDB C toolkit's epicmp when it is installed.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import wfdb
from wfdb import processing

from .data import AF, rhythm_labels


def qrs_compare(ref: np.ndarray, test: np.ndarray, fs: float, window_s: float = 0.15) -> dict:
    c = processing.compare_annotations(np.asarray(ref, dtype=int), np.asarray(test, dtype=int),
                                       int(round(window_s * fs)))
    tp = int(c.tp)
    fn = int(c.fn)
    fp = int(c.fp)
    return dict(tp=tp, fn=fn, fp=fp, sensitivity=c.sensitivity, ppv=c.positive_predictivity,
                f1=2 * tp / (2 * tp + fp + fn) if tp else 0.0)


def write_rhythm_annotation(out_dir: Path, rec: str, fs: float, n: int, win_starts: np.ndarray,
                            win_len: int, yhat: np.ndarray, ext: str = "pred") -> Path:
    """Write predicted rhythm (per window, original-sample units) as '+' annotations at every change."""
    out_dir.mkdir(parents=True, exist_ok=True)
    samples, notes = [], []
    prev = None
    for s, v in zip(win_starts, yhat):
        lab = "(AFIB" if v else "(N"
        if lab != prev:
            samples.append(int(s))
            notes.append(lab)
            prev = lab
    if not samples:
        samples, notes = [0], ["(N"]
    samples[0] = 0
    wfdb.wrann(rec, ext, np.array(samples), symbol=["+"] * len(samples), aux_note=notes, fs=fs,
               write_dir=str(out_dir))
    return out_dir / f"{rec}.{ext}"


def _episodes(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def rhythm_compare(ref_path: str, test_path: str, ref_ext: str = "atr", test_ext: str = "pred",
                   n: int | None = None, fs: float | None = None) -> dict:
    """EC57-style AF comparison from two annotation files read with wfdb.rdann.

    Duration Se = |ref AF ∩ test AF| / |ref AF|; duration +P = |ref AF ∩ test AF| / |test AF|.
    Episode Se = fraction of reference AF episodes overlapped by test AF; episode +P = fraction of test AF
    episodes overlapped by reference AF (EC57 overlap criterion). Accuracy = fraction of annotated time where
    test AF/non-AF agrees with reference AF/non-AF (AFL counts as non-AF, unannotated time is excluded).
    """
    ra = wfdb.rdann(ref_path, ref_ext)
    ta = wfdb.rdann(test_path, test_ext)
    if n is None:
        n = int(max(ra.sample.max(), ta.sample.max()) + 1)
    rl = rhythm_labels(ra.sample, ra.aux_note, n)
    tl = rhythm_labels(ta.sample, ta.aux_note, n)
    valid = rl >= 0
    r_af = (rl == AF) & valid
    t_af = (tl == AF) & valid
    inter = int(np.sum(r_af & t_af))
    res = dict(ref_af_s=r_af.sum() / (fs or 1), test_af_s=t_af.sum() / (fs or 1),
               dur_se=inter / r_af.sum() if r_af.sum() else np.nan,
               dur_ppv=inter / t_af.sum() if t_af.sum() else np.nan,
               accuracy=float(np.mean(r_af[valid] == t_af[valid])) if valid.any() else np.nan)
    re, te = _episodes(r_af), _episodes(t_af)
    res["ref_episodes"] = len(re)
    res["test_episodes"] = len(te)
    res["ep_tp_se"] = sum(1 for a, b in re if t_af[a:b].any())
    res["ep_tp_ppv"] = sum(1 for a, b in te if r_af[a:b].any())
    res["ep_se"] = res["ep_tp_se"] / len(re) if re else np.nan
    res["ep_ppv"] = res["ep_tp_ppv"] / len(te) if te else np.nan
    res["inter_samples"] = inter
    res["ref_af_samples"] = int(r_af.sum())
    res["test_af_samples"] = int(t_af.sum())
    res["valid_samples"] = int(valid.sum())
    res["agree_samples"] = int(np.sum(r_af[valid] == t_af[valid]))
    return res


def aggregate_rhythm(rows: list[dict]) -> dict:
    s = lambda k: sum(r[k] for r in rows)
    return dict(dur_se=s("inter_samples") / max(1, s("ref_af_samples")),
                dur_ppv=s("inter_samples") / max(1, s("test_af_samples")),
                ep_se=s("ep_tp_se") / max(1, s("ref_episodes")),
                ep_ppv=s("ep_tp_ppv") / max(1, s("test_episodes")),
                accuracy=s("agree_samples") / max(1, s("valid_samples")),
                ref_episodes=s("ref_episodes"), test_episodes=s("test_episodes"))


def find_epicmp() -> str | None:
    for c in (os.environ.get("EPICMP"), shutil.which("epicmp"),
              str(Path(__file__).resolve().parents[2] / "tools/wfdb-install/bin/epicmp")):
        if c and Path(c).exists():
            return c
    return None


def run_epicmp(epicmp: str, db_dir: Path, rec: str, pred_dir: Path, test_ext: str = "pred",
               from_start: bool = False) -> dict | None:
    """Run 'epicmp -r rec -a atr pred -L -A out' (WFDB C toolkit, EC57 AF episode/duration comparison).

    By default epicmp starts 5 min into the record (EC57); from_start=True adds '-f 0' (whole record).
    Returns the parsed line-format row (ESe, E+P, DSe, D+P in %, durations) or None on failure.
    """
    with tempfile.TemporaryDirectory() as td:
        for ext in ("hea", "atr"):
            shutil.copy(db_dir / f"{rec}.{ext}", Path(td) / f"{rec}.{ext}")
        shutil.copy(pred_dir / f"{rec}.{test_ext}", Path(td) / f"{rec}.{test_ext}")
        env = dict(os.environ, WFDB=td)
        lib = Path(epicmp).resolve().parents[1]
        env["LD_LIBRARY_PATH"] = f"{lib / 'lib'}:{lib / 'lib64'}:" + env.get("LD_LIBRARY_PATH", "")
        cmd = [epicmp, "-r", rec, "-a", "atr", test_ext, "-L", "-A", "af.txt"] + (["-f", "0"] if from_start else [])
        subprocess.run(cmd, cwd=td, env=env, capture_output=True, text=True, timeout=120)
        f = Path(td) / "af.txt"
        if not f.exists():
            return None
        lines = [l.split() for l in f.read_text().splitlines() if l.strip() and l.split()[0] == rec]
        if not lines:
            return None
        t = lines[-1]
        num = lambda v: float(v) if v not in ("-",) else float("nan")
        return dict(rec=rec, TPs=int(t[1]), FN=int(t[2]), TPp=int(t[3]), FP=int(t[4]), ESe=num(t[5]),
                    EPP=num(t[6]), DSe=num(t[7]), DPP=num(t[8]), ref_dur=t[9], test_dur=t[10])
