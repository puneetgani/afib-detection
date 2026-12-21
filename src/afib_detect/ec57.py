"""ANSI/AAMI EC57:2012/(R)2020 test protocol for the AF detector (Python equivalents of WFDB bxb / epicmp).

Implements, from the text of the standard:

* Test sets (3.1, 3.2.5, A.3.1): every MIT-BIH Arrhythmia record except the four paced records (102, 104, 107,
  217 -> 44 records, Table A.1) and the 12 NST records (118/119 at 24, 18, 12, 6, 0, -6 dB; the noise-only
  records bw, em, ma are excluded, 3.1.2).
* Learning period (3.1.1): the first 5 min of every record is not scored; the whole remainder is.
* Beat-by-beat comparison (4.3.2): 150 ms match window, the "closer than the next label" pairing rule, O/X
  pseudo-beats (X inside unreadable segments), test beats inside reference VF segments not counted, the
  learning-period boundary rule of step a). Gives QRS Se / +P (A.3.5.2) and the shutdown statistics.
* Heart rate (4.3.3.1): the device's heart-rate measurement compared with the same measurement made on the
  reference beats, error as % of the mean reference heart rate, RMS per record.
* AF comparison (4.5, A.3.5.3): episode Se / +P (overlap criterion), duration Se / +P, time to detection and
  a false-positive (false AF) report. "AF" means atrial fibrillation OR flutter (2.1), so reference (AFIB and
  (AFL both count as reference AF.
* Beat classification (4.2, 4.3, A.3.5.2): reference beats mapped to the AAMI classes N/S/V/F/Q (AAMI_CLASS),
  the full Table 3 matrix from the same pairing as the QRS comparison (bxb_classes), VEB / SVEB Se, +P, FPR and
  the shutdown percentages.
* Run-by-run comparison (4.4, A.3.5.3): VE and SVE run sensitivity / positive-predictivity matrices (Tables 7, 8)
  and couplet / short-run / long-run Se and +P (run_compare). Reference VF segments count as VE long runs and
  reference AF / AFL segments as SVE long runs (4.4.2).
* Aggregates (A.3.5.1): gross (pooled counts / durations) and average (mean of record values), plus
  record-level bootstrap 95 % confidence limits for the gross statistics.

The device output for each record is written as a WFDB annotation file (4.2) so a third party can re-score it
with the WFDB tools: beats as 'N' (the device makes no beat-class claim) and rhythm changes as '+' annotations
with aux '(AFIB' / '(N'.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import wfdb

from . import data as D

LEARNING_S = 300.0           # 3.1.1
MATCH_S = 0.150              # 4.3.1
NST_RECORDS = [f"{b}e{s}" for b in ("118", "119") for s in ("24", "18", "12", "06", "00", "_6")]
REF_AF_RHYTHMS = ("(AFIB", "(AFL")   # 2.1: AF = atrial fibrillation or atrial flutter (supplementary "af_afl")
# Primary AF comparison (4.5) as the reference program epicmp scores it (WFDB 10.7 app/epicmp.c, default, i.e.
# EC38:2007 behaviour without -x): reference AF episodes are (AFIB segments only; reference atrial flutter is not
# AF, so device AF during flutter counts against +P. Verified against epicmp (scripts/wfdb_crosscheck.py).
EPICMP_AF_RHYTHMS = ("(AFIB",)


def ec57_records(root: Path, include_paced: bool = False, include_aha: bool = False) -> list[tuple[str, str]]:
    """The complete EC57 AF test (3.2.5): 44 non-paced MIT-BIH records + 12 NST records.

    include_paced adds MIT-BIH 102/104/107/217: the device has no pace-artifact hardware, so 3.1.2 requires
    these to be reported record by record, but they are always excluded from aggregate statistics.

    include_aha appends the AHA DB records found under root / "ahadb" (aha_records(); with include_paced also
    AHA 2202 / 8205). The AHA DB is required by 3.2.1-3.2.3 (QRS, heart rate, VEB) but not by 3.2.5 (AF), and
    it is licensed (ECRI), so it is off by default and silently contributes nothing when absent.
    """
    mit = [r for r in D.list_records("mitdb", root) if include_paced or r not in D.MITDB_PACED]
    nst = [r for r in D.list_records("nstdb", root) if r in NST_RECORDS]
    out = [("mitdb", r) for r in mit] + [("nstdb", r) for r in nst]
    if include_aha:
        out += [(AHA_DB, r) for r in aha_records(root, include_paced=include_paced)]
    return out


# ----------------------------------------------------------------------------- AHA DB (3.2.1-3.2.3, Table A.1)
# The AHA Database for Evaluation of Ventricular Arrhythmia Detectors (ECRI; not distributed with PhysioNet).
# Records are expected as WFDB records (header + signal + reference annotator 'atr', e.g. converted from the
# ECRI distribution with the WFDB program a2m) in root / "ahadb", named by the 35-min record IDs of Table A.1.
#
# Learning period and record length (3.1.1, A.3.1): the 35-min version is used. As for MIT-BIH, the first 5 min
# (LEARNING_S) are a learning period and the remaining 30 min are the test period, so score_record() /
# score_record_classes() apply unchanged. If the 3-hour version is used (record IDs with second digit "0", e.g.
# 1001 instead of 1201), only its final 35 min may be presented to the device (A.3.1, Table A.1 note): trim each
# record to its last 35 min and name it with the 35-min ID before placing it here.
#
# The AHA DB has no atrial fibrillation / flutter rhythm annotations relevant to AF scoring: on AHA records the AF
# comparison (4.5) has no reference episodes, and any device AF there is a false AF episode. AHA results are for
# Table 1 (QRS, VEB, heart rate, shutdown, ventricular runs; VF where claimed, 3.2.4) and are reported as their
# own group, never pooled with MIT-BIH / NST.
AHA_DB = "ahadb"
AHA_PACED = ("2202", "8205")                                   # 3.1.2: paced records, always excluded
AHA_RECORDS: tuple[str, ...] = tuple(
    [str(r) for r in range(1201, 1211)]
    + ["2201"] + [str(r) for r in range(2203, 2211)]
    + [str(r) for s in (3, 4, 5, 6, 7) for r in range(s * 1000 + 201, s * 1000 + 211)]
    + [str(r) for r in range(8201, 8205)] + [str(r) for r in range(8206, 8211)]
)                                                               # Table A.1: the 78 AHA records of a complete test
AHA_RECORD_S = 35 * 60                                          # 35-min version (A.3.1)


def aha_records(root: Path, include_paced: bool = False) -> list[str]:
    """AHA DB records (Table A.1) present as WFDB records in root / "ahadb", in Table A.1 order.

    A record is present when its header file <rec>.hea exists. Returns [] when the directory does not exist
    (the database is licensed and usually absent). include_paced adds 2202 / 8205 (report record by record only;
    they are excluded from all aggregate statistics, 3.1.2).
    """
    d = Path(root) / AHA_DB
    if not d.is_dir():
        return []
    wanted = AHA_RECORDS + (AHA_PACED if include_paced else ())
    return [r for r in wanted if (d / f"{r}.hea").is_file()]


def aha_missing(root: Path) -> list[str]:
    """Table A.1 AHA records (the 78 of a complete test) not found in root / "ahadb"."""
    have = set(aha_records(root))
    return [r for r in AHA_RECORDS if r not in have]


def source_subject(db: str, rec: str) -> str:
    """Subject whose ECG a record contains: NST records are MIT-BIH 118 / 119 with added noise."""
    if db == "nstdb":
        return D.subject_id("mitdb", rec[:3])
    return D.subject_id(db, rec)


# ----------------------------------------------------------------------------- reference annotations
@dataclass
class Reference:
    fs: float
    n: int
    beats: np.ndarray                      # all beat labels (sample numbers)
    vf: list[tuple[int, int]]              # '[' .. ']' ventricular flutter / fibrillation segments
    unreadable: list[tuple[int, int]]      # 'U' pairs
    rhythm_s: np.ndarray = field(default_factory=lambda: np.array([], int))
    rhythm_aux: list[str] = field(default_factory=list)
    beat_symbols: list[str] = field(default_factory=list)   # MIT-BIH symbol of every entry of `beats`


def _pairs(samples: np.ndarray, symbols: list[str], open_: str, close: str, n: int) -> list[tuple[int, int]]:
    out, start = [], None
    for s, c in zip(samples, symbols):
        if c == open_ and start is None:
            start = int(s)
        elif c == close and start is not None:
            out.append((start, int(s)))
            start = None
    if start is not None:
        out.append((start, n))
    return out


def load_reference(db: str, rec: str, root: Path) -> Reference:
    base = str(root / db / rec)
    h = wfdb.rdheader(base)
    a = wfdb.rdann(base, "atr")
    sym = list(a.symbol)
    isb = np.array([s in D.BEAT_SYMBOLS for s in sym], dtype=bool)
    beats = a.sample[isb]
    bsym = np.array(sym, dtype=object)[isb]
    order = np.argsort(beats, kind="stable")
    aux = [x.strip("\x00 ").strip() if x else "" for x in a.aux_note]
    rh = [(int(s), x) for s, x in zip(a.sample, aux) if x.startswith("(")]
    unread = _pairs(a.sample, sym, "U", "U", h.sig_len) + _unreadable_noise(a.sample, sym, a.subtype, h.sig_len)
    return Reference(float(h.fs), int(h.sig_len), beats[order].astype(np.int64),
                     _pairs(a.sample, sym, "[", "]", h.sig_len), unread,
                     np.array([r[0] for r in rh], dtype=np.int64), [r[1] for r in rh],
                     [str(x) for x in bsym[order]])


def _unreadable_noise(samples, symbols, subtypes, n) -> list[tuple[int, int]]:
    """Unreadable segments marked by '~' (noise) annotations, as MIT-BIH / NST do.

    WFDB noise subtype: bits 0-3 = signal 0-3 noisy, bits 4-7 = signal 0-3 unreadable, -1 = all unreadable. A
    segment runs from a '~' with any unreadable bit to the next '~'.
    """
    out, start = [], None
    for s, c, t in zip(samples, symbols, subtypes):
        if c != "~":
            continue
        unread = int(t) == -1 or (int(t) & 0xF0) != 0
        if start is not None:
            out.append((start, int(s)))
            start = None
        if unread:
            start = int(s)
    if start is not None:
        out.append((start, n))
    return out


def _in_any(x: np.ndarray, segs: list[tuple[int, int]]) -> np.ndarray:
    m = np.zeros(len(x), dtype=bool)
    for a, b in segs:
        m |= (x >= a) & (x < b)
    return m


# ----------------------------------------------------------------------------- 4.2 AAMI beat classes
# MIT-BIH / WFDB beat symbol -> AAMI class (4.2), following the usual EC57 / AAMI convention (as used by WFDB bxb
# and the AAMI-class literature):
#   N  normal and bundle-branch-block beats:                                                        N L R B
#   S  supraventricular ectopic beats, premature AND escape: aberrated APC, APC, nodal premature,
#      SVPB, atrial escape, nodal (junctional) escape, supraventricular escape:                       a A J S e j n
#   V  ventricular premature, R-on-T premature, ventricular escape:                                 V r E
#   F  fusion of ventricular and normal:                                                            F
#   Q  paced, fusion of paced and normal, unclassifiable:                                           / f Q ?
# EC57 4.2 lists atrial / nodal escape beats under S, and the reference program WFDB bxb (10.7, app/bxb.c amap(),
# SVEB reporting) maps AESC / NESC / SVESC to S. Verified against bxb -L on MIT-BIH (scripts/wfdb_crosscheck.py).
# (The beat-classifier training labels in beatclass*.py follow the de Chazal convention, e / j / n in N.)
AAMI_CLASS: dict[str, str] = {
    **{c: "N" for c in "NLRB"},
    **{c: "S" for c in "aAJSejn"},
    **{c: "V" for c in "VrE"},
    "F": "F",
    **{c: "Q" for c in "/fQ?"},
}
AAMI_CLASSES = "NSVFQ"
REF_ROWS = "NSVFQOX"        # Table 3 rows (reference label)
ALG_COLS = "nsvfqox"        # Table 3 columns (algorithm label)


def aami_class(symbol: str) -> str:
    """AAMI class (N/S/V/F/Q) of one beat symbol; N/S/V/F/Q map to themselves. Unknown beat symbols are Q."""
    return AAMI_CLASS.get(str(symbol), "Q")


def aami_classes(symbols) -> np.ndarray:
    return np.array([aami_class(c) for c in symbols], dtype="<U1")


# ----------------------------------------------------------------------------- 4.3.2 beat-by-beat
def _pair_beats(ref_beats, test_beats, fs: float, start: int, end: int, ref_vf=(), dead=()) -> list:
    """The 4.3.2 pairing. Returns [(ref_index | -1, test_index | -1, in_dead_segment)], one entry per counted pair.

    Indices refer to the caller's (possibly unsorted) arrays. -1 is a pseudo-beat; in_dead_segment says whether
    that pseudo-beat is X (unreadable / shut down) rather than O. Implements: the 150 ms window, the "closer than
    the next label" rule (b1 i / b2 i), step a) at the start of the test period, test beats in reference VF not
    counted.
    """
    w = int(round(MATCH_S * fs))
    R0 = np.asarray(ref_beats, dtype=np.int64)
    T0 = np.asarray(test_beats, dtype=np.int64)
    ri = np.argsort(R0, kind="stable")
    ti = np.argsort(T0, kind="stable")
    ti = ti[~_in_any(T0[ti], list(ref_vf))]               # test beats during reference VF are not counted
    ri = ri[(R0[ri] >= start) & (R0[ri] < end)]
    ti = ti[(T0[ti] >= start - w) & (T0[ti] < end)]       # step a): a match may lie just before the test period
    R, T = R0[ri], T0[ti]
    dead = list(dead)
    out = []
    i = j = 0
    INF = np.iinfo(np.int64).max
    while i < len(R) or j < len(T):
        Tr = R[i] if i < len(R) else INF
        tt = T[j] if j < len(T) else INF
        if tt < Tr:                                       # case b1: t precedes T
            tn = T[j + 1] if j + 1 < len(T) else INF
            if Tr != INF and abs(Tr - tt) <= w and abs(Tr - tt) < abs(tn - Tr):
                out.append((int(ri[i]), int(ti[j]), False)); i += 1; j += 1
            else:
                # step a): an unmatched test beat before the test period, or within 150 ms after its start,
                # is not counted
                if tt >= start + w:
                    out.append((-1, int(ti[j]), bool(_in_any(np.array([tt]), dead)[0])))
                j += 1
        else:                                             # case b2: t does not precede T
            Tn = R[i + 1] if i + 1 < len(R) else INF
            if tt != INF and abs(tt - Tr) <= w and abs(tt - Tr) < abs(Tn - tt):
                out.append((int(ri[i]), int(ti[j]), False)); i += 1; j += 1
            else:
                out.append((int(ri[i]), -1, bool(_in_any(np.array([Tr]), dead)[0])))
                i += 1
    return out


def bxb(ref_beats: np.ndarray, test_beats: np.ndarray, fs: float, start: int, end: int,
        ref_vf: list[tuple[int, int]] = (), unreadable: list[tuple[int, int]] = (),
        test_shutdown: list[tuple[int, int]] = ()) -> dict:
    """QRS beat-by-beat comparison over the test period [start, end), EC57 4.3.2.

    Returns QTP, QFN, QFP, the X-pseudo-beat counts (Nx: reference beat missed during a segment marked
    unreadable / shut down; Xn: test beat during such a segment) and QRS Se / +P.
    """
    pairs = _pair_beats(ref_beats, test_beats, fs, start, end, ref_vf, list(unreadable) + list(test_shutdown))
    tp = fn = fp = nx = xn = 0
    for r, t, x in pairs:
        if r >= 0 and t >= 0:
            tp += 1
        elif t < 0:
            fn += 1; nx += x
        else:
            fp += 1; xn += x
    se = tp / (tp + fn) if tp + fn else np.nan
    ppv = tp / (tp + fp) if tp + fp else np.nan
    return dict(QTP=tp, QFN=fn, QFP=fp, Nx=nx, Xn=xn, qrs_se=se, qrs_ppv=ppv,
                pct_beats_missed_shutdown=nx / (tp + fn) if tp + fn else np.nan)


def bxb_classes(ref_samples, ref_classes, test_samples, test_classes, fs: float, start: int, end: int,
                ref_vf: list[tuple[int, int]] = (), unreadable: list[tuple[int, int]] = (),
                test_shutdown: list[tuple[int, int]] = ()) -> dict:
    """Labelled beat-by-beat comparison (4.3, Table 3) with the statistics of A.3.5.2.

    ref_classes / test_classes are beat symbols (MIT-BIH symbols or N/S/V/F/Q), mapped with aami_class(). Uses the
    same pairing as bxb(). Returns:
      matrix  7x7 int array, rows REF_ROWS (N S V F Q O X), columns ALG_COLS (n s v f q o x)
      cells   {"Nn": .., "Ns": .., ...} the same counts by name
      plus    the statistics of class_stats(): QTP QFN QFP qrs_se qrs_ppv, VTP VFN VFP VTN veb_se veb_ppv veb_fpr,
              SVTP SVFN SVFP SVTN sveb_se sveb_ppv sveb_fpr, pct_beats_missed_shutdown, pct_ns_missed_shutdown,
              pct_v_missed_shutdown, pct_f_missed_shutdown, n_ref_N .. n_ref_Q (reference beats per class).
    """
    rc = aami_classes(ref_classes)
    tc = np.char.lower(aami_classes(test_classes))
    if len(rc) != len(ref_samples) or len(tc) != len(test_samples):
        raise ValueError("samples and classes must have equal lengths")
    pairs = _pair_beats(ref_samples, test_samples, fs, start, end, ref_vf, list(unreadable) + list(test_shutdown))
    m = np.zeros((7, 7), dtype=np.int64)
    for r, t, x in pairs:
        row = REF_ROWS.index(rc[r]) if r >= 0 else (6 if x else 5)
        col = ALG_COLS.index(tc[t]) if t >= 0 else (6 if x else 5)
        m[row, col] += 1
    return dict(matrix=m, **class_stats(m))


def _cells(m: np.ndarray) -> dict:
    return {R + c: int(m[i, j]) for i, R in enumerate(REF_ROWS) for j, c in enumerate(ALG_COLS)
            if not (i >= 5 and j >= 5)}


def class_stats(m: np.ndarray) -> dict:
    """A.3.5.2 statistics from a Table 3 matrix (one record, or a sum over records for gross statistics)."""
    m = np.asarray(m, dtype=np.int64)
    c = _cells(m)
    g = lambda names: sum(c[k] for k in names.split())
    beat = lambda R: " ".join(R + x for x in "nsvfq")
    QTP = sum(g(beat(R)) for R in "NSVFQ")
    QFN = sum(c[R + "o"] + c[R + "x"] for R in "NSVFQ")
    QFP = sum(c[P + x] for P in "OX" for x in "nsvfq")
    # VEB: Fv and Qv are in neither VTP nor VFP (A.3.5.2)
    VTP = c["Vv"]
    VFN = g("Vn Vs Vf Vq Vo Vx")
    VFP = g("Nv Sv Ov Xv")
    VTN = sum(c[R + x] for R in "NSFQOX" for x in "nfqs")
    # SVEB: Qs is in neither SVTP nor SVFP
    SVTP = c["Ss"]
    SVFN = g("Sn Sv Sf Sq So Sx")
    SVFP = g("Ns Vs Fs Os Xs")
    SVTN = sum(c[R + x] for R in "NVFQOX" for x in "nvfq")
    row = lambda R: sum(c[R + x] for x in "nsvfqox")
    r = lambda a, b: a / b if b else np.nan
    return dict(
        cells=c, QTP=QTP, QFN=QFN, QFP=QFP, qrs_se=r(QTP, QTP + QFN), qrs_ppv=r(QTP, QTP + QFP),
        VTP=VTP, VFN=VFN, VFP=VFP, VTN=VTN,
        veb_se=r(VTP, VTP + VFN), veb_ppv=r(VTP, VTP + VFP), veb_fpr=r(VFP, VTN + VFP),
        SVTP=SVTP, SVFN=SVFN, SVFP=SVFP, SVTN=SVTN,
        sveb_se=r(SVTP, SVTP + SVFN), sveb_ppv=r(SVTP, SVTP + SVFP), sveb_fpr=r(SVFP, SVTN + SVFP),
        Nx=c["Nx"], Sx=c["Sx"], Vx=c["Vx"], Fx=c["Fx"], Qx=c["Qx"],
        pct_beats_missed_shutdown=r(g("Nx Sx Vx Fx Qx"), QTP + QFN),
        # A.3.5.2 prints the N+S denominator without Ns and Ss; all N and S reference beats are used here
        pct_ns_missed_shutdown=r(c["Nx"] + c["Sx"], row("N") + row("S")),
        pct_v_missed_shutdown=r(c["Vx"], row("V")),
        pct_f_missed_shutdown=r(c["Fx"], row("F")),
        **{f"n_ref_{R}": row(R) for R in "NSVFQ"},
    )


# ----------------------------------------------------------------------------- 4.4 run-by-run
RUN_TARGET = {"V": frozenset("VF"), "S": frozenset("S")}
LONG = 6                     # matrix index of "> 5" (and of a VF / AF segment, a long run by 4.4.2)


def _merge(segs, lo: int, hi: int) -> list[tuple[int, int]]:
    out = []
    for a, b in sorted((max(int(a), lo), min(int(b), hi)) for a, b in segs):
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


class _RunStream:
    """One annotation file seen as runs of target beats (4.4.2).

    Elements in time order: target beats (V or F; or S), other beats (break a run), and forced long-run segments
    (VF for VE runs, AF / AFL for SVE runs; beats inside them are absorbed). Runs cannot cross the beginning / end
    of the test period or of an unreadable segment. O / X pseudo-beats do not exist here (4.2, 4.4.2).
    """

    def __init__(self, samples, classes, kind: str, start: int, end: int, forced=(), delim=()):
        target = RUN_TARGET[kind]
        s = np.asarray(samples, dtype=np.int64)
        c = aami_classes(classes)
        o = np.argsort(s, kind="stable")
        s, c = s[o], c[o]
        keep = (s >= start) & (s < end)
        forced = _merge(forced, start, end)
        keep &= ~_in_any(s, forced)
        s, c = s[keep], c[keep]
        t0 = np.r_[s, [a for a, _ in forced]].astype(np.int64)
        t1 = np.r_[s, [b - 1 for _, b in forced]].astype(np.int64)
        k = np.r_[np.where(np.isin(c, list(target)), 1, 0), np.full(len(forced), LONG)].astype(np.int64)
        o = np.argsort(t0, kind="stable")
        self.t0, self.t1, self.w = t0[o], t1[o], k[o]       # w: 0 = breaking beat, 1 = target beat, 6 = segment
        # boundaries where runs are cut: every unreadable-segment edge inside the test period
        b = np.unique([x for seg in delim for x in seg if start < x < end]).astype(np.int64)
        self.reg0 = np.searchsorted(b, self.t0, side="right")
        self.reg1 = np.searchsorted(b, self.t1, side="right")

    def runs(self) -> list[tuple[int, int, int]]:
        """[(time of first label, time of last label, length index 1..6)]"""
        out, cur, first = [], 0, 0
        for i in range(len(self.w)):
            if self.w[i] == 0 or (cur and self.reg0[i] != self.reg1[i - 1]):
                if cur:
                    out.append((int(self.t0[first]), int(self.t1[i - 1]), min(cur, LONG)))
                cur = 0
            if self.w[i]:
                if not cur:
                    first = i
                cur += int(self.w[i])
        if cur:
            out.append((int(self.t0[first]), int(self.t1[-1]), min(cur, LONG)))
        return out

    def longest(self, lo: int, hi: int) -> int:
        """Length index (0..6) of the longest run of target labels within the window [lo, hi]."""
        i0 = int(np.searchsorted(self.t1, lo, side="left"))
        i1 = int(np.searchsorted(self.t0, hi, side="right"))
        best = cur = 0
        for i in range(i0, i1):
            if self.w[i] == 0 or (cur and self.reg0[i] != self.reg1[i - 1]):
                cur = 0
            cur += int(self.w[i])
            best = max(best, cur)
        return min(best, LONG)


def run_compare(ref_samples, ref_classes, test_samples, test_classes, fs: float, start: int, end: int,
                kind: str = "V", ref_long=(), test_long=(), unreadable=(), test_shutdown=()) -> dict:
    """Run-by-run comparison (4.4.3, 4.4.4) for VE runs (kind="V": V or F labels) or SVE runs (kind="S").

    ref_long / test_long: segments that count as long runs (4.4.2): reference VF ('[' .. ']') for kind "V",
    reference AF / AFL rhythm segments for kind "S" (and the device's own VF / AF output, if it is to be scored as
    such). Runs are cut by non-target beats and by the edges of the test period and of unreadable / shut-down
    segments. Returns S (run sensitivity matrix, Table 7) and P (run positive predictivity matrix, Table 8) as
    7x7 int arrays indexed [reference length, algorithm length] with index 6 = "> 5", n_ref_runs, n_test_runs and
    the couplet / short-run / long-run statistics of run_stats().
    """
    if kind not in RUN_TARGET:
        raise ValueError("kind must be 'V' or 'S'")
    w = int(round(MATCH_S * fs))
    delim = list(unreadable) + list(test_shutdown)
    ref = _RunStream(ref_samples, ref_classes, kind, start, end, ref_long, delim)
    tst = _RunStream(test_samples, test_classes, kind, start, end, test_long, delim)
    S = np.zeros((7, 7), dtype=np.int64)
    P = np.zeros((7, 7), dtype=np.int64)
    rr, tr = ref.runs(), tst.runs()
    for a, b, n in rr:                                   # 4.4.3: each reference run, window +-150 ms
        S[n, tst.longest(a - w, b + w)] += 1
    for a, b, n in tr:                                   # 4.4.4: each test run, window +-150 ms
        P[ref.longest(a - w, b + w), n] += 1
    return dict(kind=kind, S=S, P=P, n_ref_runs=len(rr), n_test_runs=len(tr), **run_stats(S, P))


def run_stats(S: np.ndarray, P: np.ndarray) -> dict:
    """Couplet (C), short-run (S) and long-run (L) Se / +P from the run matrices, A.3.5.3."""
    S = np.asarray(S); P = np.asarray(P)
    CTPs = int(S[2, 2:].sum()); CFN = int(S[2, :2].sum())
    CTPp = int(P[2:, 2].sum()); CFP = int(P[:2, 2].sum())
    STPs = int(S[3:6, 3:].sum()); SFN = int(S[3:6, :3].sum())
    STPp = int(P[3:, 3:6].sum()); SFP = int(P[:3, 3:6].sum())
    LTPs = int(S[6, 6]); LFN = int(S[6, :6].sum())
    LTPp = int(P[6, 6]); LFP = int(P[:6, 6].sum())
    r = lambda a, b: a / b if b else np.nan
    return dict(CTPs=CTPs, CFN=CFN, CTPp=CTPp, CFP=CFP, STPs=STPs, SFN=SFN, STPp=STPp, SFP=SFP,
                LTPs=LTPs, LFN=LFN, LTPp=LTPp, LFP=LFP,
                couplet_se=r(CTPs, CTPs + CFN), couplet_ppv=r(CTPp, CTPp + CFP),
                short_se=r(STPs, STPs + SFN), short_ppv=r(STPp, STPp + SFP),
                long_se=r(LTPs, LTPs + LFN), long_ppv=r(LTPp, LTPp + LFP))


# ----------------------------------------------------------------------------- 4.4 runs: port of WFDB rxr
# A line-by-line port of the reference program rxr (WFDB 10.7.0, app/rxr.c, G. Moody, GPL-2.0-or-later), so that
# the run-by-run statistics are those of the reference implementation named in EC57 4.2, including its handling
# of AF: inside an AF (or AFL: rxr tests the aux text for "(AF") rhythm segment every N / L / R / B beat counts
# as an SVEB, the AF onset counts as a maximum-length (> 5) SVE run, and a V / F / N / Q beat or an unreadable
# segment ends the run; VF ('[' / '(VF') is the VE counterpart. Each annotation file (reference and device) is
# mapped with its own AF / VF / unreadable state, exactly as rxr's amap() does. Verified record by record
# against the rxr binary (scripts/wfdb_crosscheck.py).
_RXR_BEAT = {**{c: "N" for c in "NLRB"}, **{c: "S" for c in "JASaejn"}, **{c: "V" for c in "VrE"}, "F": "F",
             **{c: "Q" for c in "Q?/f"}}


@dataclass
class _RxrAnn:
    time: int
    sym: str
    sub: int = 0
    aux: str = ""


def read_ann_stream(path_base: str, ext: str) -> list[_RxrAnn]:
    """Every annotation of a WFDB annotation file, in file order (as WFDB getann() returns them)."""
    a = wfdb.rdann(path_base, ext)
    aux = [x.strip("\x00 ").strip() if x else "" for x in a.aux_note]
    return [_RxrAnn(int(t), str(c), int(st), x) for t, c, st, x in zip(a.sample, a.symbol, a.subtype, aux)]


class _Rxr:
    """State and procedures of rxr.c for one record; `run(stat, type)` is rxr(stat, type)."""

    def __init__(self, ref: list[_RxrAnn], test: list[_RxrAnn], start: int, match_dt: int, end_time: int = 0):
        self.files = (ref, test)
        self.start, self.match_dt, self.end_time = start, match_dt, end_time
        # rxr.c's annot[] is global: rxr() resets only its .time fields, so each pass starts with the other file's
        # annotation left over from the previous pass (it is read by find_longest_run's first loop).
        self.annot = [_RxrAnn(0, ""), _RxrAnn(0, "")]

    # --- getann / iannsettime
    def _getann(self, i: int):
        f = self.files[i]
        if self.pos[i] >= len(f):
            return None
        x = f[self.pos[i]]
        self.pos[i] += 1
        return _RxrAnn(x.time, x.sym, x.sub, x.aux)        # a copy: rxr may overwrite anntyp

    def _initamap(self):
        self.inaf, self.invf, self.unreadable = [0, 0], [0, 0], [0, 0]

    def amap(self, an: _RxrAnn, i: int) -> str:
        c = an.sym
        if c in _RXR_BEAT:
            m = _RXR_BEAT[c]
            return ("S" if self.inaf[i] else "N") if m == "N" else m
        if c == "~":                                        # NOISE
            if (an.sub & 0x30) == 0x30:
                if self.unreadable[i]:
                    return "O"
                self.unreadable[i] = 1
                return "U"
            if self.unreadable[i]:
                self.unreadable[i] = 0
                return "C"
            return "O"
        if c == "[":                                        # VFON
            if self.invf[i]:
                return "O"
            self.inaf[i] = 0; self.invf[i] = 1
            return "["
        if c == "]":                                        # VFOFF
            if not self.invf[i]:
                return "O"
            self.invf[i] = 0
            return "]"
        if c == "+":                                        # RHYTHM
            if not an.aux:
                return "O"
            if an.aux.startswith("(AF"):
                if self.inaf[i]:
                    return "O"
                self.inaf[i] = 1; self.invf[i] = 0
                return "{"
            if an.aux.startswith("(VF"):
                if self.invf[i]:
                    return "O"
                self.inaf[i] = 0; self.invf[i] = 1
                return "["
            if self.inaf[i]:
                self.inaf[i] = 0
                return "}"
            if self.invf[i]:
                self.invf[i] = 0
                return "]"
            return "O"
        return "O"

    # --- find_longest_run
    def find_longest_run(self, a: int, t0: int, t1: int, type_: int) -> int:
        annot = self.annot
        length = len0 = 0
        if self.f_end < 0 or self.f_end > t0:
            return 6
        if annot[a].time < 0:
            return 0
        while annot[a].time < t0:
            if (type_ == 0 and self.amap(annot[a], a) == "[") or (type_ == 1 and self.amap(annot[a], a) == "{"):
                while True:
                    x = self._getann(a)
                    if x is None:
                        self.f_end = -1
                        return 6
                    annot[a] = x
                    am = self.amap(annot[a], a)
                    if not ((type_ == 0 and am not in "]{U") or (type_ == 1 and am not in "}[U")):
                        break
                if annot[a].time > t0:
                    self.f_end = annot[a].time
                    return 6
            x = self._getann(a)
            if x is None:
                annot[a].time = -1
                return 0
            annot[a] = x
        while annot[a].time <= t1:
            m = self.amap(annot[a], a)
            if m in "NQU":
                if len0 > length:
                    length = len0
                len0 = 0
            elif m in "VF":
                if type_ == 0:
                    if len0 < 6:
                        len0 += 1
                else:
                    if len0 > length:
                        length = len0
                    len0 = 0
            elif m == "[":
                if type_ == 0:
                    while True:
                        x = self._getann(a)
                        if x is None:
                            self.f_end = -1
                            return 6
                        annot[a] = x
                        if self.amap(annot[a], a) in "]{U":
                            break
                    self.f_end = annot[a].time
                    return 6
                if len0 > length:
                    length = len0
                len0 = 0
            elif m == "S":
                if type_ == 1:
                    if len0 < 6:
                        len0 += 1
                else:
                    if len0 > length:
                        length = len0
                    len0 = 0
            elif m == "{":
                if type_ == 1:
                    while True:
                        x = self._getann(a)
                        if x is None:
                            self.f_end = -1
                            return 6
                        annot[a] = x
                        if self.amap(annot[a], a) in "}[U":
                            break
                    self.f_end = annot[a].time
                    return 6
                if len0 > length:
                    length = len0
                len0 = 0
            x = self._getann(a)
            if x is None:
                annot[a].time = -1
                break
            annot[a] = x
        return length if length > len0 else len0

    # --- rxr(stat, type)
    def run(self, stat: int, type_: int) -> np.ndarray:
        self.pos = [0, 0]                                   # iannsettime(0L)
        self._initamap()
        self.annot[0].time = self.annot[1].time = 0
        run_start = run_end = 0
        self.f_end = 0
        s = np.zeros((7, 7), dtype=np.int64)
        a, b = (0, 1) if stat == 0 else (1, 0)
        run_length = [0, 0]
        run_length[a], run_length[b] = -1, 0
        annot = self.annot
        while True:
            x = self._getann(a)
            if x is None:
                break
            annot[a] = x
            if annot[a].time >= self.start:
                if run_length[a] < 0:
                    run_length[a] = 0
                break
            m = self.amap(annot[a], a)
            if m == "[" and type_ == 0:
                run_length[a] = 6
            elif m == "{" and type_ == 1:
                run_length[a] = 6
            elif m in "]}":
                run_length[a] = 0
        if run_length[a] < 0:
            raise ValueError("rxr: no annotations in file %d" % a)
        if run_length[a] > 0:
            run_start = self.start - self.match_dt
            run_end = self.start + self.match_dt
        goflag = True
        while True:
            m = self.amap(annot[a], a)
            if run_length[a] > 0:
                ends = (m in "NQU") or (m in "VF" and type_ == 1) or (m == "S" and type_ == 0)
                if ends:
                    run_length[b] = self.find_longest_run(b, run_start, run_end, type_)
                    s[run_length[0], run_length[1]] += 1
                    run_length[a] = 0
                elif m in "VF":                             # type 0
                    if run_length[a] < 6:
                        run_length[a] += 1
                    run_end = annot[a].time + self.match_dt
                elif m == "S":                              # type 1
                    if run_length[a] < 6:
                        run_length[a] += 1
                    run_end = annot[a].time + self.match_dt
                elif (m == "]" and type_ == 0) or (m == "}" and type_ == 1):
                    run_end = annot[a].time + self.match_dt
            else:
                if m in "VF" and type_ == 0:
                    run_length[a] = 1
                    run_start = annot[a].time - self.match_dt
                    run_end = annot[a].time + self.match_dt
                elif m == "[" and type_ == 0:
                    run_length[a] = 6
                    run_start = annot[a].time - self.match_dt
                elif m == "S" and type_ == 1:
                    run_length[a] = 1
                    run_start = annot[a].time - self.match_dt
                    run_end = annot[a].time + self.match_dt
                elif m == "{" and type_ == 1:
                    run_length[a] = 6
                    run_start = annot[a].time - self.match_dt
            x = self._getann(a)
            if x is None:
                if run_length[a] > 0:
                    annot[a].sym = "Q"                      # annot[a].anntyp = UNKNOWN
                else:
                    goflag = False
            else:
                annot[a] = x
            if not (goflag and (self.end_time <= 0 or annot[a].time <= self.end_time)):
                break
        return s


def rxr_compare(ref_ann: list[_RxrAnn], test_ann: list[_RxrAnn], fs: float, kind: str = "V",
                start: int | None = None) -> dict:
    """Run-by-run comparison (4.4) exactly as WFDB rxr: kind "V" = VE runs, "S" = SVE runs.

    Returns the same dict as run_compare(): S / P (Tables 7 / 8, [reference length, algorithm length], index 6 =
    "> 5"), n_ref_runs / n_test_runs and the run_stats() statistics.
    """
    if kind not in RUN_TARGET:
        raise ValueError("kind must be 'V' or 'S'")
    start = int(round(LEARNING_S * fs)) if start is None else start
    return rxr_compare_all(ref_ann, test_ann, fs, start)[kind]


def rxr_compare_all(ref_ann: list[_RxrAnn], test_ann: list[_RxrAnn], fs: float, start: int | None = None) -> dict:
    """VE and SVE run comparisons, run in rxr's order: rxr(0,0), rxr(1,0), rxr(0,1), rxr(1,1)."""
    start = int(round(LEARNING_S * fs)) if start is None else start
    r = _Rxr(ref_ann, test_ann, start, int(round(MATCH_S * fs)))
    out = {}
    for kind, t in (("V", 0), ("S", 1)):
        S, P = r.run(0, t), r.run(1, t)
        out[kind] = dict(kind=kind, S=S, P=P, n_ref_runs=int(S.sum()), n_test_runs=int(P.sum()), **run_stats(S, P))
    return out


# ----------------------------------------------------------------------------- 4.3.3.1 heart rate
def heart_rate_series(beats: np.ndarray, fs: float, starts: np.ndarray, w: int) -> np.ndarray:
    """The device's heart-rate measurement: 60 / mean RR of the beats inside each analysis window (bpm).

    The same function is applied to the reference beats to obtain the reference heart rate (4.3.3.1: the
    reference method matches the device method). Windows with < 4 beats give NaN (no measurement).
    """
    beats = np.sort(np.asarray(beats))
    out = np.full(len(starts), np.nan)
    for k, s in enumerate(starts):
        lo, hi = np.searchsorted(beats, [s, s + w])
        if hi - lo >= 4:
            out[k] = 60.0 / (np.mean(np.diff(beats[lo:hi])) / fs)
    return out


def hr_error(ref_hr: np.ndarray, test_hr: np.ndarray) -> dict:
    """RMS heart-rate error, with each error expressed as % of the mean reference heart rate (4.3.3.1).

    Every reference measurement is accounted for: windows where the reference has a heart rate but the device
    produced none (too few detected beats) are counted in hr_device_missing and reported, not hidden.
    """
    ref_ok = np.isfinite(ref_hr)
    m = ref_ok & np.isfinite(test_hr)
    missing = int(np.sum(ref_ok & ~np.isfinite(test_hr)))
    base = dict(hr_ref_n=int(ref_ok.sum()), hr_device_missing=missing,
                hr_ref_mean=float(np.mean(ref_hr[ref_ok])) if ref_ok.any() else np.nan)
    if not m.any():
        return dict(base, hr_n=0, hr_rms_bpm=np.nan, hr_rms_pct=np.nan, hr_sq_err_sum=0.0)
    err = test_hr[m] - ref_hr[m]
    rms = float(np.sqrt(np.mean(err ** 2)))
    return dict(base, hr_n=int(m.sum()), hr_rms_bpm=rms, hr_rms_pct=100 * rms / base["hr_ref_mean"],
                hr_sq_err_sum=float(np.sum(err ** 2)))


# ----------------------------------------------------------------------------- 4.5 AF comparison
def rhythm_mask(rhythm_s: np.ndarray, rhythm_aux: list[str], n: int, labels: tuple[str, ...]) -> np.ndarray:
    m = np.zeros(n, dtype=bool)
    for k, (s, a) in enumerate(zip(rhythm_s, rhythm_aux)):
        e = rhythm_s[k + 1] if k + 1 < len(rhythm_s) else n
        if a in labels:
            m[max(0, s):min(n, e)] = True
    return m


def episodes(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], np.asarray(mask).astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def af_compare(ref_af: np.ndarray, test_af: np.ndarray, fs: float, start: int) -> dict:
    """EC57 4.5 over the test period [start, n): episodes are clipped to the test period."""
    r = ref_af.copy(); t = test_af.copy()
    r[:start] = False; t[:start] = False
    re, te = episodes(r), episodes(t)
    inter = int(np.sum(r & t))
    tps = [(a, b) for a, b in re if t[a:b].any()]
    tpp = [(a, b) for a, b in te if r[a:b].any()]
    delays = [(a + int(np.argmax(t[a:b])) - a) / fs for a, b in tps]   # onset -> first device-AF sample
    return dict(ref_episodes=len(re), test_episodes=len(te), TPs=len(tps), FN=len(re) - len(tps),
                TPp=len(tpp), FP=len(te) - len(tpp),
                ep_se=len(tps) / len(re) if re else np.nan, ep_ppv=len(tpp) / len(te) if te else np.nan,
                ref_af_s=r.sum() / fs, test_af_s=t.sum() / fs, overlap_s=inter / fs,
                dur_se=inter / r.sum() if r.sum() else np.nan, dur_ppv=inter / t.sum() if t.sum() else np.nan,
                detection_delays_s=delays,
                false_af_episodes=[(a / fs, b / fs) for a, b in te if not r[a:b].any()],
                missed_episodes=[(a / fs, b / fs) for a, b in re if not t[a:b].any()])


# ----------------------------------------------------------------------------- device output -> annotations
def postprocess(yhat: np.ndarray, min_af: int, min_gap: int) -> np.ndarray:
    """Fill non-AF gaps shorter than min_gap windows, then drop AF runs shorter than min_af windows."""
    y = np.asarray(yhat, dtype=bool).copy()
    if min_gap > 0:
        for a, b in episodes(~y):
            if a > 0 and b < len(y) and b - a < min_gap:
                y[a:b] = True
    if min_af > 1:
        for a, b in episodes(y):
            if b - a < min_af:
                y[a:b] = False
    return y


def window_mask(yhat: np.ndarray, starts: np.ndarray, n: int) -> np.ndarray:
    """Per-sample device AF mask; each decision holds until the next window starts (the tail keeps the last)."""
    m = np.zeros(n, dtype=bool)
    for k, (s, v) in enumerate(zip(starts, yhat)):
        e = starts[k + 1] if k + 1 < len(starts) else n
        if v:
            m[s:e] = True
    return m


def _write_ann(out_dir: Path, rec: str, fs: float, beats, symbols, af_mask: np.ndarray, ext: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    ann = [(int(b), str(c), "") for b, c in zip(beats, symbols)]
    d = np.flatnonzero(np.diff(af_mask.astype(np.int8))) + 1
    for s in np.r_[0, d]:
        ann.append((int(s), "+", "(AFIB" if af_mask[s] else "(N"))
    ann.sort(key=lambda x: (x[0], x[1] != "+"))
    wfdb.wrann(rec, ext, np.array([a[0] for a in ann], dtype=np.int64), symbol=[a[1] for a in ann],
               aux_note=[a[2] for a in ann], fs=fs, write_dir=str(out_dir))
    return out_dir / f"{rec}.{ext}"


def write_test_annotations(out_dir: Path, rec: str, fs: float, beats: np.ndarray, af_mask: np.ndarray,
                           ext: str = "ec57") -> Path:
    """WFDB annotation file with the device output: 'N' at every detected beat, '+' rhythm changes."""
    return _write_ann(out_dir, rec, fs, beats, ["N"] * len(beats), af_mask, ext)


def write_test_annotations_classes(out_dir: Path, rec: str, fs: float, beats: np.ndarray, classes,
                                   af_mask: np.ndarray, ext: str = "ec57") -> Path:
    """As write_test_annotations, but each beat carries the device's class (written as its AAMI class symbol
    N / S / V / F / Q, all valid WFDB beat codes)."""
    if len(classes) != len(beats):
        raise ValueError("one class per beat required")
    return _write_ann(out_dir, rec, fs, beats, list(aami_classes(classes)), af_mask, ext)


def read_test_annotations(path_base: str, ext: str = "ec57") -> tuple[np.ndarray, np.ndarray, list[str]]:
    a = wfdb.rdann(path_base, ext)
    sym = np.array(a.symbol)
    aux = [x.strip("\x00 ").strip() if x else "" for x in a.aux_note]
    rh = [(int(s), x) for s, x, c in zip(a.sample, aux, sym) if c == "+" and x.startswith("(")]
    return (a.sample[sym != "+"].astype(np.int64), np.array([r[0] for r in rh], dtype=np.int64),
            [r[1] for r in rh])


def read_test_annotations_classes(path_base: str, ext: str = "ec57"
                                  ) -> tuple[np.ndarray, list[str], np.ndarray, list[str]]:
    """Read a device annotation file with labelled beats.

    Returns (beat samples, beat symbols, rhythm-change samples, rhythm aux strings). Only beat annotations
    (symbols in AAMI_CLASS) are returned as beats; symbols are as written (map with aami_classes()).
    """
    a = wfdb.rdann(path_base, ext)
    sym = list(a.symbol)
    aux = [x.strip("\x00 ").strip() if x else "" for x in a.aux_note]
    isb = np.array([c in AAMI_CLASS for c in sym], dtype=bool)
    rh = [(int(s), x) for s, x, c in zip(a.sample, aux, sym) if c == "+" and x.startswith("(")]
    return (a.sample[isb].astype(np.int64), [c for c, b in zip(sym, isb) if b],
            np.array([r[0] for r in rh], dtype=np.int64), [r[1] for r in rh])


def score_record(db: str, rec: str, root: Path, test_base: str, hr_window_s: float = 30.0,
                 ext: str = "ec57") -> dict:
    """Score one record's test annotation file against its reference (.atr), EC57 test period only."""
    ref = load_reference(db, rec, root)
    fs, n = ref.fs, ref.n
    start = int(round(LEARNING_S * fs))
    tb, trs, tra = read_test_annotations(test_base, ext)
    out = dict(db=db, rec=rec, fs=fs, test_period_s=(n - start) / fs)
    out.update(bxb(ref.beats, tb, fs, start, n, ref.vf, ref.unreadable))
    w = int(round(hr_window_s * fs))
    st = np.arange(start, n, w)                   # the whole test period; the last window may be shorter
    out.update(hr_error(heart_rate_series(ref.beats, fs, st, w), heart_rate_series(tb, fs, st, w)))
    test_af = rhythm_mask(trs, tra, n, ("(AFIB",))
    out["af"] = af_compare(rhythm_mask(ref.rhythm_s, ref.rhythm_aux, n, EPICMP_AF_RHYTHMS), test_af, fs, start)
    out["af_afl"] = af_compare(rhythm_mask(ref.rhythm_s, ref.rhythm_aux, n, REF_AF_RHYTHMS), test_af, fs, start)
    out["total_shutdown_s"] = 0.0   # the device never suspends analysis (it emits no U annotations)
    return out


# ----------------------------------------------------------------------------- aggregates
def _ratio(a, b):
    return a / b if b else np.nan


def gross_af(rows: list[dict], key: str = "af") -> dict:
    s = lambda k: sum(r[key][k] for r in rows)
    return dict(ep_se=_ratio(s("TPs"), s("ref_episodes")), ep_ppv=_ratio(s("TPp"), s("test_episodes")),
                dur_se=_ratio(s("overlap_s"), s("ref_af_s")), dur_ppv=_ratio(s("overlap_s"), s("test_af_s")))


def _nanmean(v):
    v = np.asarray(v, dtype=float)
    return float(np.nanmean(v)) if np.isfinite(v).any() else np.nan


def average_af(rows: list[dict], key: str = "af") -> dict:
    return {k: _nanmean([r[key][k] for r in rows]) for k in ("ep_se", "ep_ppv", "dur_se", "dur_ppv")}


def gross_qrs(rows: list[dict]) -> dict:
    s = lambda k: sum(r[k] for r in rows)
    hr_n = s("hr_n")
    return dict(qrs_se=_ratio(s("QTP"), s("QTP") + s("QFN")), qrs_ppv=_ratio(s("QTP"), s("QTP") + s("QFP")),
                pct_beats_missed_shutdown=_ratio(s("Nx"), s("QTP") + s("QFN")),
                hr_rms_bpm=float(np.sqrt(s("hr_sq_err_sum") / hr_n)) if hr_n else np.nan)


def average_qrs(rows: list[dict]) -> dict:
    return {k: _nanmean([r[k] for r in rows]) for k in ("qrs_se", "qrs_ppv", "hr_rms_pct")}


def bootstrap_ci(rows: list[dict], fn, n_boot: int = 2000, seed: int = 0) -> dict:
    """Record-level bootstrap (A.3.5.1) 95 % limits for each statistic returned by fn(rows)."""
    rng = np.random.default_rng(seed)
    keys = list(fn(rows))
    vals = {k: [] for k in keys}
    for _ in range(n_boot):
        g = fn([rows[i] for i in rng.integers(0, len(rows), len(rows))])
        for k in keys:
            vals[k].append(g[k])
    return {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for k, v in vals.items()}


# ----------------------------------------------------------------------------- beat classes / runs: records
def score_record_classes(db: str, rec: str, root: Path, test_base: str, ext: str = "ec57",
                         test_af_as_sve_run: bool = True) -> dict:
    """Beat-class (4.3) and run-by-run (4.4) scoring of one record's labelled test annotation file.

    Returns dict(db, rec, beat_class=bxb_classes(..), runs_v=.., runs_s=..). The run comparisons are those of the
    reference program rxr (rxr_compare_all, a port of rxr.c): AF / AFL and VF segments of either file are handled
    as rxr does. runs_v_segment / runs_s_segment keep the earlier segment-based interpretation (run_compare: each
    reference AF / AFL or VF segment is one long run, 4.4.2) for comparison only. test_af_as_sve_run applies to
    the segment-based comparison only (rxr always reads the device's rhythm annotations).
    """
    ref = load_reference(db, rec, root)
    fs, n = ref.fs, ref.n
    start = int(round(LEARNING_S * fs))
    tb, tsym, trs, tra = read_test_annotations_classes(test_base, ext)
    ref_af = episodes(rhythm_mask(ref.rhythm_s, ref.rhythm_aux, n, REF_AF_RHYTHMS))
    test_af = episodes(rhythm_mask(trs, tra, n, ("(AFIB",))) if test_af_as_sve_run else []
    out = dict(db=db, rec=rec)
    out["beat_class"] = bxb_classes(ref.beats, ref.beat_symbols, tb, tsym, fs, start, n, ref.vf, ref.unreadable)
    rx = rxr_compare_all(read_ann_stream(str(root / db / rec), "atr"), read_ann_stream(test_base, ext), fs, start)
    out["runs_v"], out["runs_s"] = rx["V"], rx["S"]
    out["runs_v_segment"] = run_compare(ref.beats, ref.beat_symbols, tb, tsym, fs, start, n, "V",
                                        ref_long=ref.vf, unreadable=ref.unreadable)
    out["runs_s_segment"] = run_compare(ref.beats, ref.beat_symbols, tb, tsym, fs, start, n, "S",
                                        ref_long=ref_af, test_long=test_af, unreadable=ref.unreadable)
    return out


def _get(r: dict, key):
    return r if key is None else r[key]


_CLASS_RATES = ("qrs_se", "qrs_ppv", "veb_se", "veb_ppv", "veb_fpr", "sveb_se", "sveb_ppv", "sveb_fpr",
                "pct_beats_missed_shutdown", "pct_ns_missed_shutdown", "pct_v_missed_shutdown",
                "pct_f_missed_shutdown")
_RUN_RATES = ("couplet_se", "couplet_ppv", "short_se", "short_ppv", "long_se", "long_ppv")


def gross_beat_class(rows: list[dict], key: str | None = "beat_class") -> dict:
    """Gross (A.3.5.1) beat-classification statistics: the matrices are summed over records, then the A.3.5.2
    formulas applied. Scalar values only (usable with bootstrap_ci)."""
    m = sum((np.asarray(_get(r, key)["matrix"]) for r in rows), np.zeros((7, 7), dtype=np.int64))
    st = class_stats(m)
    return {k: st[k] for k in _CLASS_RATES}


def average_beat_class(rows: list[dict], key: str | None = "beat_class") -> dict:
    """Average (A.3.5.1) statistics: mean over records of each record's value (undefined values skipped)."""
    return {k: _nanmean([_get(r, key)[k] for r in rows]) for k in _CLASS_RATES}


def gross_runs(rows: list[dict], key: str | None = "runs_v") -> dict:
    """Gross couplet / short-run / long-run Se and +P from the run matrices summed over records (A.3.5.3)."""
    S = sum((np.asarray(_get(r, key)["S"]) for r in rows), np.zeros((7, 7), dtype=np.int64))
    P = sum((np.asarray(_get(r, key)["P"]) for r in rows), np.zeros((7, 7), dtype=np.int64))
    st = run_stats(S, P)
    return {k: st[k] for k in _RUN_RATES}


def average_runs(rows: list[dict], key: str | None = "runs_v") -> dict:
    return {k: _nanmean([_get(r, key)[k] for r in rows]) for k in _RUN_RATES}
