"""Record loading, resampling and rhythm labelling.

Rhythm labels per sample: 1 = AFIB, 2 = AFL (atrial flutter), 0 = any other rhythm, -1 = unknown
(before the first rhythm annotation).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import resample_poly
from math import gcd

AF, AFL, OTHER, UNKNOWN = 1, 2, 0, -1

# afdb records without signal files
AFDB_NO_SIGNAL = {"00735", "03665"}
# mitdb records 201 and 202 come from the same subject
MITDB_SAME_SUBJECT = {"202": "201"}
# mitdb paced records (excluded by AAMI convention)
MITDB_PACED = {"102", "104", "107", "217"}
BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ?")
# databases whose .atr file carries the reference beat labels (afdb's .atr has rhythm only)
ATR_BEAT_DBS = {"mitdb", "nstdb", "ltafdb", "svdb", "incartdb", "ltdb"}
# signal used per database (default: the first). INCART is 12-lead: lead II is the closest to MIT-BIH's MLII.
LEAD_INDEX = {"incartdb": 1}


def data_root(cfg_root: str | None = None) -> Path:
    return Path(cfg_root or os.environ.get("AFIB_DATA_DIR", "data"))


def list_records(db: str, root: Path) -> list[str]:
    recs_file = root / db / "RECORDS"
    recs = [r.strip() for r in recs_file.read_text().split() if r.strip()]
    if db == "afdb":
        recs = [r for r in recs if r not in AFDB_NO_SIGNAL]
    return recs


def _incart_patients(root: Path | None = None) -> dict[str, str]:
    """INCART record -> patient (75 records from 32 patients, files-patients-diagnoses.txt)."""
    f = (root or data_root()) / "incartdb" / "files-patients-diagnoses.txt"
    out, patient = {}, None
    if f.exists():
        for line in f.read_text().splitlines():
            line = line.strip()
            if line.startswith("patient"):
                patient = line.split()[1]
            elif patient and line.startswith("I") and all(t.startswith("I") for t in line.split()):
                out.update({r: f"p{patient}" for r in line.split()})
    return out


_INCART = {}


def subject_id(db: str, rec: str) -> str:
    if db == "mitdb":
        rec = MITDB_SAME_SUBJECT.get(rec, rec)
    if db == "incartdb":
        if not _INCART:
            _INCART.update(_incart_patients())
        rec = _INCART.get(rec, rec)
    return f"{db}/{rec}"


def resample(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    if int(fs_in) == int(fs_out):
        return x.astype(np.float32)
    g = gcd(int(fs_in), int(fs_out))
    return resample_poly(x, int(fs_out) // g, int(fs_in) // g).astype(np.float32)


def rhythm_labels(sample: np.ndarray, aux: list[str], n: int) -> np.ndarray:
    """Per-sample rhythm label array from rhythm annotations (aux_note starting with '(')."""
    lab = np.full(n, UNKNOWN, dtype=np.int8)
    pts = [(s, a.strip("\x00 ").strip()) for s, a in zip(sample, aux) if a and a.strip("\x00 ").startswith("(")]
    for i, (s, a) in enumerate(pts):
        e = pts[i + 1][0] if i + 1 < len(pts) else n
        v = AF if a == "(AFIB" else AFL if a == "(AFL" else OTHER
        lab[max(0, s):min(n, e)] = v
    return lab


def reference_beats(db: str, rec: str, root: Path) -> tuple[np.ndarray, str]:
    """Reference beat locations (original sample units).

    mitdb, nstdb, ltafdb: beat annotations in .atr. afdb: manually corrected .qrsc where available, else .qrs.
    """
    base = str(root / db / rec)
    if db in ATR_BEAT_DBS:
        a = wfdb.rdann(base, "atr")
        m = np.array([s in BEAT_SYMBOLS for s in a.symbol], dtype=bool)
        return a.sample[m], "atr"
    for ext in ("qrsc", "qrs"):
        if Path(f"{base}.{ext}").exists():
            a = wfdb.rdann(base, ext)
            return a.sample, ext
    return np.array([], dtype=int), "none"


@dataclass
class Record:
    db: str
    rec: str
    fs_orig: float
    fs: float
    signal: np.ndarray          # lead 0 at fs, float32 mV
    labels: np.ndarray          # per-sample rhythm labels at fs
    ref_beats: np.ndarray       # beat sample indices at fs
    ref_beats_orig: np.ndarray  # beat sample indices at fs_orig
    ref_beat_ext: str
    n_orig: int

    @property
    def subject(self) -> str:
        return subject_id(self.db, self.rec)


def load_record(db: str, rec: str, root: Path, fs: float = 128, cache: bool = True) -> Record:
    cdir = root / "cache" / f"fs{int(fs)}"
    cpath = cdir / f"{db}_{rec}.npz"
    if cache and cpath.exists():
        z = np.load(cpath, allow_pickle=False)
        return Record(db, rec, float(z["fs_orig"]), fs, z["signal"], z["labels"], z["ref_beats"],
                      z["ref_beats_orig"], str(z["ref_beat_ext"]), int(z["n_orig"]))
    base = str(root / db / rec)
    sig, fields = wfdb.rdsamp(base, channels=[LEAD_INDEX.get(db, 0)])
    fs0 = float(fields["fs"])
    x = np.nan_to_num(sig[:, 0])
    n0 = len(x)
    ann = wfdb.rdann(base, "atr")
    lab0 = rhythm_labels(ann.sample, ann.aux_note, n0)
    xs = resample(x, fs0, fs)
    idx = np.minimum((np.arange(len(xs)) * fs0 / fs).astype(int), n0 - 1)
    lab = lab0[idx]
    rb0, ext = reference_beats(db, rec, root)
    rb = np.round(rb0 * fs / fs0).astype(int)
    rb = rb[(rb >= 0) & (rb < len(xs))]
    r = Record(db, rec, fs0, fs, xs, lab, rb, rb0, ext, n0)
    if cache:
        cdir.mkdir(parents=True, exist_ok=True)
        np.savez(cpath, signal=xs, labels=lab, ref_beats=rb, ref_beats_orig=rb0, ref_beat_ext=ext,
                 fs_orig=fs0, n_orig=n0)
    return r
