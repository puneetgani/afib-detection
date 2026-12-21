"""Build the ANSI/AAMI EC57 algorithm test-report package (v3 device) from the frozen evaluation results.

Every number in the package is computed by this script from the frozen inputs, with the statistics helpers of
src/afib_detect/ec57.py (class_stats, run_stats, gross_* / average_*), so the figures are identical to the
evaluation. Nothing is typed by hand.

Inputs (read only):
  results/ec57/ec57_results_v3.json   per-record results and per-database summary of the v3 evaluation
  results/ec57/model_v3.json          device identification (v3, current)
  results/ec57/model_v2.json          device identification (v2, superseded)
  results/ec57/model.json             device identification (v1, superseded)
  results/beatclass_v3/model.json     beat classifier identification and training data
  results/ec57/device_correlation.json  host-compiler device correlation (v1)
  results/ec57/wfdb_crosscheck.json   cross-check of the comparisons with the WFDB programs bxb / rxr / epicmp
  results/ec57/annotations_v3/        the device's WFDB test annotation files (episode start / stop times)
  data/mitdb, data/nstdb              reference annotations (.atr) (episode start / stop times)

Outputs: docs/regulatory/submission/ (fixed-width .txt and .csv reports in the layouts of EC57 Annex A, the PDF
test report, README.md and MANIFEST.sha256).

Run:  PYTHONPATH=src:scripts .venv/bin/python scripts/ec57_submission_report.py
(The v2 package and this script's v2 form are kept in git history, commit 7658de1.)
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import importlib.metadata as md
import json
import math
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from afib_detect import ec57 as E

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "ec57" / "ec57_results_v3.json"
MODEL = ROOT / "results" / "ec57" / "model_v3.json"
MODEL_V2 = ROOT / "results" / "ec57" / "model_v2.json"
MODEL_V1 = ROOT / "results" / "ec57" / "model.json"
BEATCLASS = ROOT / "results" / "beatclass_v3" / "model.json"
DEVCORR = ROOT / "results" / "ec57" / "device_correlation.json"
XCHECK = ROOT / "results" / "ec57" / "wfdb_crosscheck.json"
ANN = ROOT / "results" / "ec57" / "annotations_v3"
DEVICE = "v3"
DATA = ROOT / "data"
BEATDET_SRC = ROOT / "firmware" / "beatdet" / "beatdet.c"
OUT = ROOT / "docs" / "regulatory" / "submission"

PDF_NAME = "EC57_Algorithm_Test_Report.pdf"
DOC_TITLE = "ANSI/AAMI EC57 Algorithm Test Report - AF detection and N/S/V beat classification (device v3)"
STD = "ANSI/AAMI EC57:2012/(R)2020"

DBS = [  # (summary key, db, file prefix, long name)
    ("MIT-BIH", "mitdb", "mitdb", "MIT-BIH Arrhythmia Database"),
    ("NST", "nstdb", "nstdb", "MIT-BIH Noise Stress Test Database"),
]
PACED_PREFIX = "paced"

BLANK = ""          # not applicable (blank cell)
# None or NaN = undefined statistic (printed "-", as WFDB bxb / epicmp do)


# ----------------------------------------------------------------------------- small helpers
def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sha256_dir(d: Path, pattern: str) -> tuple[str, int]:
    """Combined SHA-256 of all files matching pattern under d (sorted relative path + file hash)."""
    h = hashlib.sha256()
    files = sorted(d.rglob(pattern))
    for f in files:
        h.update(f.relative_to(d).as_posix().encode())
        h.update(sha256(f).encode())
    return h.hexdigest(), len(files)


def undefined(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def mss(s: float) -> str:
    """m:ss.sss (EC57 Table A.4 duration format)."""
    ms = int(round(s * 1000))
    m, r = divmod(ms, 60000)
    return f"{m}:{r // 1000:02d}.{r % 1000:03d}"


def mmss(s: float) -> str:
    """MM:SS (EC57 A.3.5.2 total shutdown time)."""
    m, r = divmod(int(round(s)), 60)
    return f"{m:02d}:{r:02d}"


@dataclass
class Col:
    name: str
    kind: str = "int"       # str int pct pct1 pct3 f2 mss mmss sec
    csv: str | None = None  # CSV header (default: name; unit appended for durations)

    def txt(self, v) -> str:
        if isinstance(v, str):
            return v
        if undefined(v):
            return "-"
        k = self.kind
        if k == "int":
            return str(int(v))
        if k in ("pct", "pct1", "pct3"):
            nd = {"pct": 2, "pct1": 1, "pct3": 3}[k]
            return f"{100 * v:.{nd}f}"
        if k == "f2":
            return f"{v:.2f}"
        if k == "mss":
            return mss(v)
        if k == "mmss":
            return mmss(v)
        if k == "sec":
            return f"{v:.1f}"
        return str(v)

    def csvv(self, v) -> str:
        if isinstance(v, str):
            return v
        if undefined(v):
            return "-"
        k = self.kind
        if k == "int":
            return str(int(v))
        if k in ("pct", "pct1", "pct3"):
            return f"{100 * v:.4f}"
        if k == "f2":
            return f"{v:.4f}"
        if k in ("mss", "mmss", "sec"):
            return f"{v:.3f}"
        return str(v)

    @property
    def csv_name(self) -> str:
        if self.csv:
            return self.csv
        if self.kind in ("mss", "mmss", "sec"):
            return f"{self.name} (s)"
        if self.kind in ("pct", "pct1", "pct3"):
            return f"{self.name} (%)"
        return self.name


@dataclass
class Table:
    cols: list[Col]
    rows: list[list]
    caption: str = ""
    csv_suffix: str = ""          # "" = the report's main CSV; otherwise <key>_<suffix>.csv
    row_header: bool = False      # first column is a label column (matrices)


@dataclass
class Report:
    key: str                      # file stem
    title: str
    ec57: str                     # EC57 table / clause the report corresponds to
    db_label: str
    n_records: int
    notes: list[str]
    tables: list[Table]
    footer: list[str] = field(default_factory=list)


# ----------------------------------------------------------------------------- statistics (all via ec57.py)
def msum(rows, key="beat_class", field_="matrix") -> np.ndarray:
    return sum((np.asarray(r[key][field_], dtype=np.int64) for r in rows), np.zeros((7, 7), dtype=np.int64))


def condensed(m: np.ndarray) -> dict:
    """The 11 elements of Table A.2.1 from a 7x7 Table 3 matrix (rows N S V F Q O X, cols n s v f q o x).

    A.2.1 has no S row and no s column: reference S beats are counted in the N' row, device s labels in the n'
    column. N' = N+S, F' = F+Q, O' = O+X rows; n' = n+s+f+q, o' = o+x columns.
    """
    m = np.asarray(m)
    R = {"N": [0, 1], "V": [2], "F": [3, 4], "O": [5, 6]}
    C = {"n": [0, 1, 3, 4], "v": [2], "o": [5, 6]}
    g = lambda r, c: int(m[np.ix_(R[r], C[c])].sum())
    return {"Nn'": g("N", "n"), "Vn'": g("V", "n"), "Fn'": g("F", "n"), "On'": g("O", "n"),
            "Nv": g("N", "v"), "Vv": g("V", "v"), "Fv'": g("F", "v"), "Ov'": g("O", "v"),
            "No'": g("N", "o"), "Vo'": g("V", "o"), "Fo'": g("F", "o")}


COND_KEYS = ["Nn'", "Vn'", "Fn'", "On'", "Nv", "Vv", "Fv'", "Ov'", "No'", "Vo'", "Fo'"]


def sveb_cells(m: np.ndarray) -> dict:
    c = E.class_stats(m)["cells"]
    return {"Ss": c["Ss"], "Sn'": c["Sn"] + c["Sv"] + c["Sf"] + c["Sq"], "So'": c["So"] + c["Sx"],
            "Ns": c["Ns"], "Vs": c["Vs"], "Fs": c["Fs"], "Qs": c["Qs"], "Os'": c["Os"] + c["Xs"]}


SVEB_KEYS = ["Ss", "Sn'", "So'", "Ns", "Vs", "Fs", "Qs", "Os'"]
RUN_KEYS = ["CTPs", "CFN", "CTPp", "CFP", "STPs", "SFN", "STPp", "SFP", "LTPs", "LFN", "LTPp", "LFP"]
RUN_HDR = ["CTs", "CFN", "CTp", "CFP", "STs", "SFN", "STp", "SFP", "LTs", "LFN", "LTp", "LFP"]
RUN_RATES = ["couplet_se", "couplet_ppv", "short_se", "short_ppv", "long_se", "long_ppv"]
RUN_RATE_HDR = ["CSe", "C+P", "SSe", "S+P", "LSe", "L+P"]


def close(a, b, tol=1e-9) -> bool:
    if undefined(a) and undefined(b):
        return True
    if undefined(a) or undefined(b):
        return False
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


def check_dict(computed: dict, frozen: dict, what: str):
    for k, v in frozen.items():
        if k in computed and not close(computed[k], v):
            raise SystemExit(f"inconsistent {what}.{k}: recomputed {computed[k]!r} != frozen {v!r}")


# ----------------------------------------------------------------------------- AF episode details
def _rhythms(ref: E.Reference, a: int, b: int) -> str:
    out = []
    for k, s in enumerate(ref.rhythm_s):
        e = ref.rhythm_s[k + 1] if k + 1 < len(ref.rhythm_s) else ref.n
        if s < b and e > a:
            lab = ref.rhythm_aux[k].lstrip("(")
            if lab not in out:
                out.append(lab)
    return "/".join(out) if out else "-"


def af_details(row: dict) -> dict:
    """Per-episode AF detail of one record, recomputed from the frozen device annotation file and the reference
    annotations with ec57.af_compare, and checked against the frozen per-record results."""
    db, rec = row["db"], row["rec"]
    ref = E.load_reference(db, rec, DATA)
    fs, n = ref.fs, ref.n
    start = int(round(E.LEARNING_S * fs))
    _, trs, tra = E.read_test_annotations(str(ANN / db / rec), "ec57")
    test = E.rhythm_mask(trs, tra, n, ("(AFIB",))
    out = {}
    for key, labels in (("af", E.EPICMP_AF_RHYTHMS), ("af_afl", E.REF_AF_RHYTHMS)):
        refm = E.rhythm_mask(ref.rhythm_s, ref.rhythm_aux, n, labels)
        chk = E.af_compare(refm, test, fs, start)
        fz = row[key]
        for k in ("ref_episodes", "test_episodes", "TPs", "FN", "TPp", "FP"):
            if chk[k] != fz[k]:
                raise SystemExit(f"{db}/{rec} {key}.{k}: recomputed {chk[k]} != frozen {fz[k]}")
        for k in ("ref_af_s", "test_af_s", "overlap_s"):
            if not close(chk[k], fz[k]):
                raise SystemExit(f"{db}/{rec} {key}.{k} differs")
        if len(chk["detection_delays_s"]) != len(fz["detection_delays_s"]) or not all(
                close(a, b) for a, b in zip(chk["detection_delays_s"], fz["detection_delays_s"])):
            raise SystemExit(f"{db}/{rec} {key} detection delays differ")
        for k in ("false_af_episodes", "missed_episodes"):
            a, b = chk[k], fz[k]
            if len(a) != len(b) or not all(close(x[0], y[0]) and close(x[1], y[1]) for x, y in zip(a, b)):
                raise SystemExit(f"{db}/{rec} {key}.{k} differs")
        r = refm.copy(); r[:start] = False
        t = test.copy(); t[:start] = False
        eps = []
        for a, b in E.episodes(r):
            det = bool(t[a:b].any())
            eps.append(dict(start=a / fs, stop=b / fs, dur=(b - a) / fs, rhythms=_rhythms(ref, a, b),
                            detected=det, delay=(int(np.argmax(t[a:b])) / fs) if det else None,
                            overlap=float(np.sum(t[a:b])) / fs))
        false = []
        cls = E.aami_classes(ref.beat_symbols)
        for a, b in E.episodes(t):
            if r[a:b].any():
                continue
            inb = (ref.beats >= a) & (ref.beats < b)
            cnt = {c: int(np.sum(cls[inb] == c)) for c in "NSVFQ"}
            false.append(dict(start=a / fs, stop=b / fs, dur=(b - a) / fs, rhythms=_rhythms(ref, a, b), **cnt))
        out[key] = dict(eps=eps, false=false)
    return out


# ----------------------------------------------------------------------------- report builders
def rec_label(r):
    return r["rec"]


def bxb_veb_report(rows, prefix, db_label, aggregates=True, summary=None) -> Report:
    cols = [Col("Record", "str")] + [Col(k) for k in COND_KEYS] + [
        Col("Q Se", "pct"), Col("Q +P", "pct"), Col("V Se", "pct"), Col("V +P", "pct"), Col("V FPR", "pct3")]
    body = []
    for r in rows:
        m = np.asarray(r["beat_class"]["matrix"])
        st = E.class_stats(m)
        c = condensed(m)
        body.append([rec_label(r)] + [c[k] for k in COND_KEYS] +
                    [st["qrs_se"], st["qrs_ppv"], st["veb_se"], st["veb_ppv"], st["veb_fpr"]])
    footer = []
    if aggregates:
        M = msum(rows)
        c = condensed(M)
        st = E.class_stats(M)
        g = E.gross_beat_class(rows)
        a = E.average_beat_class(rows)
        if summary is not None:
            check_dict(g, summary["beat_gross"], "beat_gross")
            check_dict(a, summary["beat_average"], "beat_average")
        body.append(["Sum"] + [c[k] for k in COND_KEYS] + [BLANK] * 5)
        body.append(["Gross"] + [BLANK] * 11 + [g["qrs_se"], g["qrs_ppv"], g["veb_se"], g["veb_ppv"], g["veb_fpr"]])
        body.append(["Average"] + [BLANK] * 11 + [a["qrs_se"], a["qrs_ppv"], a["veb_se"], a["veb_ppv"], a["veb_fpr"]])
        footer.append(f"Total QRS complexes: {st['QTP'] + st['QFN']}        Total VEBs: {st['VTP'] + st['VFN']}")
        if summary is not None:
            ci = summary["beat_gross_ci95"]
            footer.append("Record-level bootstrap 95 % limits of the gross statistics (A.3.5.1): " + ", ".join(
                f"{lab} {100 * ci[k][0]:.2f}-{100 * ci[k][1]:.2f}" for lab, k in
                (("Q Se", "qrs_se"), ("Q +P", "qrs_ppv"), ("V Se", "veb_se"), ("V +P", "veb_ppv"),
                 ("V FPR", "veb_fpr"))))
    footer.append(f"Summary of results from {len(rows)} records")
    notes = [
        "Condensed 11-element matrix (Table A.2.1) computed from each record's full 7x7 Table 3 matrix",
        "(rows N S V F Q O X = reference, columns n s v f q o x = device). Table A.2.1 has no S row or s column:",
        "reference S beats are counted in the N' row and device s labels in the n' column. Definitions:",
        "  rows: N' = N+S, V, F' = F+Q, O' = O+X;  columns: n' = n+s+f+q, v, o' = o+x.",
        "  Nn' Vn' Fn' On' = rows N' V F' O' x column n';  Nv Vv Fv' Ov' = rows x column v;",
        "  No' Vo' Fo' = rows N' V F' x column o'. (Nv and Vv are N'v and Vv.)",
        "Q Se, Q +P, V Se, V +P and V FPR use the full-matrix formulas of A.3.5.2 (class_stats); they are identical",
        "to the condensed-matrix values (Fv and Qv are in neither VTP nor VFP). All values in percent.",
        "Sum = cell sums over records; Gross = statistics of the summed matrix; Average = mean of record values",
        "over records where defined ('-' = undefined, zero denominator).",
    ]
    return Report(f"{prefix}_bxb_beat_by_beat", "Beat-by-beat comparison, line format (QRS and VEB)",
                  "EC57 Annex A Table A.2 (line format) with Table A.2.1 (condensed matrix); statistics A.3.5.2; "
                  "comparison 4.3.2", db_label, len(rows), notes, [Table(cols, body)], footer)


def bxb_sveb_report(rows, prefix, db_label, aggregates=True, summary=None) -> Report:
    cols = [Col("Record", "str")] + [Col(k) for k in SVEB_KEYS] + [
        Col("S Se", "pct"), Col("S +P", "pct"), Col("S FPR", "pct3")]
    body = []
    for r in rows:
        m = np.asarray(r["beat_class"]["matrix"])
        st = E.class_stats(m)
        c = sveb_cells(m)
        body.append([rec_label(r)] + [c[k] for k in SVEB_KEYS] + [st["sveb_se"], st["sveb_ppv"], st["sveb_fpr"]])
    footer = []
    if aggregates:
        M = msum(rows)
        c = sveb_cells(M)
        st = E.class_stats(M)
        g = E.gross_beat_class(rows)
        a = E.average_beat_class(rows)
        body.append(["Sum"] + [c[k] for k in SVEB_KEYS] + [BLANK] * 3)
        body.append(["Gross"] + [BLANK] * 8 + [g["sveb_se"], g["sveb_ppv"], g["sveb_fpr"]])
        body.append(["Average"] + [BLANK] * 8 + [a["sveb_se"], a["sveb_ppv"], a["sveb_fpr"]])
        footer.append(f"Total QRS complexes: {st['QTP'] + st['QFN']}        Total SVEBs: {st['SVTP'] + st['SVFN']}")
        if summary is not None:
            ci = summary["beat_gross_ci95"]
            footer.append("Record-level bootstrap 95 % limits of the gross statistics: " + ", ".join(
                f"{lab} {100 * ci[k][0]:.2f}-{100 * ci[k][1]:.2f}" for lab, k in
                (("S Se", "sveb_se"), ("S +P", "sveb_ppv"), ("S FPR", "sveb_fpr"))))
    footer.append(f"Summary of results from {len(rows)} records")
    notes = [
        "SVEB IS REPORTED FOR INFORMATION ONLY. SVEB detection is NOT claimed for this device: the device's S labels",
        "are used internally by the AF detector; whether to claim SVEB detection is undecided (REGULATORY_GAPS.md).",
        "Cells from the 7x7 Table 3 matrix: Ss; Sn' = Sn+Sv+Sf+Sq (reference S, device another beat class);",
        "So' = So+Sx (reference S missed); Ns, Vs, Fs = reference N, V, F labelled s by the device; Qs = reference Q",
        "labelled s (shown for completeness; excluded from SVTP and SVFP by A.3.5.2); Os' = Os+Xs (device s with no",
        "reference beat). SVTP = Ss, SVFN = Sn'+So', SVFP = Ns+Vs+Fs+Os'. S Se / +P / FPR per A.3.5.2, in percent.",
    ]
    return Report(f"{prefix}_bxb_sveb", "Beat-by-beat comparison, line format (SVEB, information only)",
                  "EC57 A.3.5.2 SVEB statistics, line format modelled on Table A.2", db_label, len(rows), notes,
                  [Table(cols, body)], footer)


def matrix_report(rows, prefix, db_label) -> Report:
    M = msum(rows)
    names = list(E.REF_ROWS)
    cols = [Col("Reference", "str")] + [Col(c) for c in E.ALG_COLS] + [Col("Total")]
    body = []
    for i, R in enumerate(names):
        cells = [("-" if (i >= 5 and j >= 5) else int(M[i, j])) for j in range(7)]
        tot = int(sum(M[i, j] for j in range(7) if not (i >= 5 and j >= 5)))
        body.append([R] + cells + [tot])
    c = condensed(M)
    ccols = [Col("Reference", "str"), Col("n' (n+s+f+q)", csv="n'"), Col("v"), Col("o' (o+x)", csv="o'")]
    cbody = [["N' (N+S)", c["Nn'"], c["Nv"], c["No'"]], ["V", c["Vn'"], c["Vv"], c["Vo'"]],
             ["F' (F+Q)", c["Fn'"], c["Fv'"], c["Fo'"]], ["O' (O+X)", c["On'"], c["Ov'"], "-"]]
    notes = [
        "Gross (summed over records) beat-by-beat comparison matrix. Rows = reference label (AAMI class of the",
        "reference annotation: N S V F Q; O = no reference beat matched a device beat; X = device beat inside a",
        "reference unreadable segment). Columns = device label (n s v f q; o = reference beat not detected;",
        "x = reference beat not detected while the device was shut down). Oo, Ox, Xo, Xx are not defined ('-').",
        "Layout follows the 4.3 Table 3 order (with the S row and s column of 4.2); Table A.2.2 lists the same",
        "elements with S last. The device outputs only N, S and V labels, so columns f and q are zero.",
        "AAMI class mapping of the reference symbols (EC57 4.2; as WFDB bxb): N = N L R B; S = a A J S e j n",
        "(escape beats e, j, n are S); V = V r E; F = F;",
        "Q = / f Q ?. Bundle-branch-block beats (L, R) are class N; the device makes no LBBB / RBBB claim.",
        "Second table: the condensed 11-element matrix of Table A.2.1 computed from the same gross matrix.",
    ]
    return Report(f"{prefix}_beat_matrix", "Beat-by-beat summary matrix (gross)",
                  "EC57 Annex A Table A.2.2 (matrix format) and Table A.2.1 (condensed); 4.3 Table 3",
                  db_label, len(rows), notes,
                  [Table(cols, body, "Full summary matrix (Table A.2.2 elements)", "", True),
                   Table(ccols, cbody, "Condensed 11-element matrix (Table A.2.1)", "condensed", True)],
                  [f"Summary of results from {len(rows)} records"])


def shutdown_report(rows, prefix, db_label, aggregates=True, summary=None) -> Report:
    cols = [Col("Record", "str"), Col("Nx+Sx"), Col("Vx"), Col("Fx"), Col("Qx"),
            Col("% beats missed", "pct"), Col("% N and S missed", "pct"), Col("% V missed", "pct"),
            Col("% F missed", "pct"), Col("Total shutdown time", "mmss", csv="Total shutdown time (s)")]
    body = []
    for r in rows:
        st = E.class_stats(np.asarray(r["beat_class"]["matrix"]))
        body.append([rec_label(r), st["Nx"] + st["Sx"], st["Vx"], st["Fx"], st["Qx"],
                     st["pct_beats_missed_shutdown"], st["pct_ns_missed_shutdown"], st["pct_v_missed_shutdown"],
                     st["pct_f_missed_shutdown"], r["total_shutdown_s"]])
    footer = []
    if aggregates:
        st = E.class_stats(msum(rows))
        g = E.gross_beat_class(rows)
        a = E.average_beat_class(rows)
        body.append(["Sum", st["Nx"] + st["Sx"], st["Vx"], st["Fx"], st["Qx"], BLANK, BLANK, BLANK, BLANK,
                     sum(r["total_shutdown_s"] for r in rows)])
        body.append(["Gross"] + [BLANK] * 4 + [g["pct_beats_missed_shutdown"], g["pct_ns_missed_shutdown"],
                                               g["pct_v_missed_shutdown"], g["pct_f_missed_shutdown"], BLANK])
        body.append(["Average"] + [BLANK] * 4 + [a["pct_beats_missed_shutdown"], a["pct_ns_missed_shutdown"],
                                                 a["pct_v_missed_shutdown"], a["pct_f_missed_shutdown"], BLANK])
    footer.append(f"Summary of results from {len(rows)} records")
    notes = [
        "Shutdown statistics of A.3.5.2 from the beat-by-beat matrix. The device never suspends analysis and",
        "writes no shutdown (U) annotations, so total shutdown time is 00:00 for every record; reference beats",
        "inside reference-unreadable segments that the device did not detect would be counted in the x column.",
        "% N and S missed: denominator = all reference N and S beats (rows N and S of the matrix). The formula",
        "printed in A.3.5.2 omits Ns and Ss from the denominator; with every x cell zero the result is the same.",
        "'-' = undefined (no reference beats of that class in the test period). Values in percent.",
    ]
    return Report(f"{prefix}_shutdown", "Shutdown report, line format",
                  "EC57 Annex A Table A.3; statistics A.3.5.2", db_label, len(rows), notes,
                  [Table(cols, body)], footer)


def runs_report(rows, prefix, db_label, kind, aggregates=True, summary=None) -> Report:
    key = "runs_v" if kind == "V" else "runs_s"
    cols = [Col("Record", "str")] + [Col(h, csv=k) for h, k in zip(RUN_HDR, RUN_KEYS)] + [
        Col(h, "pct1") for h in RUN_RATE_HDR]
    body = []
    for r in rows:
        st = E.run_stats(np.asarray(r[key]["S"]), np.asarray(r[key]["P"]))
        check_dict(st, {k: r[key][k] for k in RUN_KEYS + RUN_RATES}, f"{r['rec']}.{key}")
        body.append([rec_label(r)] + [st[k] for k in RUN_KEYS] + [st[k] for k in RUN_RATES])
    tables = []
    footer = []
    if aggregates:
        S = msum(rows, key, "S")
        P = msum(rows, key, "P")
        st = E.run_stats(S, P)
        g = E.gross_runs(rows, key)
        a = E.average_runs(rows, key)
        if summary is not None:
            check_dict(g, summary[f"{key}_gross"], f"{key}_gross")
            check_dict(a, summary[f"{key}_average"], f"{key}_average")
        body.append(["Sum"] + [st[k] for k in RUN_KEYS] + [BLANK] * 6)
        body.append(["Gross"] + [BLANK] * 12 + [g[k] for k in RUN_RATES])
        body.append(["Average"] + [BLANK] * 12 + [a[k] for k in RUN_RATES])
        footer.append(f"Total couplets: {st['CTPs'] + st['CFN']}        Total short runs: {st['STPs'] + st['SFN']}"
                      f"        Total long runs: {st['LTPs'] + st['LFN']}        (reference)")
        footer.append(f"Device: couplets {st['CTPp'] + st['CFP']}, short runs {st['STPp'] + st['SFP']}, "
                      f"long runs {st['LTPp'] + st['LFP']}")
    footer.append(f"Summary of results from {len(rows)} records")
    tables.append(Table(cols, body, "Couplet and run performance, line format (Table A.7)"))
    if aggregates:
        lab = ["0", "1", "2", "3", "4", "5", ">5"]
        mcols = [Col("Ref run length", "str")] + [Col(f"Alg {x}", csv=f"alg_{x}") for x in lab]
        for M, nm, sfx, cap in ((S, "Table 7", "table7_sensitivity", "Run sensitivity summary matrix (Table 7), gross"),
                                (P, "Table 8", "table8_positive_predictivity",
                                 "Run positive predictivity summary matrix (Table 8), gross")):
            mb = [[lab[i]] + [("-" if i == 0 and j == 0 else int(M[i, j])) for j in range(7)] for i in range(7)]
            tables.append(Table(mcols, mb, cap, sfx, True))
    what = "Ventricular (VE)" if kind == "V" else "Supraventricular (SVE)"
    notes = [
        f"{what} run-by-run comparison (4.4). Run target labels: "
        + ("V or F (ventricular ectopic and fusion beats)." if kind == "V" else "S (supraventricular ectopic beats)."),
        "Couplet = run of 2, short run = 3 to 5, long run = more than 5 (matrix index '>5'). Computed exactly as",
        "the reference program rxr (WFDB 10.7; ec57.rxr_compare_all is a port of rxr.c, verified against rxr).",
        "Runs are broken by any other beat label and by unreadable segments (4.4.2); the match window is 150 ms.",
        ("Reference and device VF segments count as VE long runs (4.4.2)." if kind == "V" else
         "Inside an AF or AFL rhythm segment (of either file) every N-class beat counts as an SVEB and the AF onset"
         " as a long run; a V / F beat ends the run and the next S beat starts a new one (rxr)."),
        "Counts: CTs/CFN = couplet true positive / false negative (sensitivity matrix, Table 7); CTp/CFP = couplet",
        "true positive / false positive (positive-predictivity matrix, Table 8); S.. = short runs; L.. = long runs;",
        "formulas of A.3.5.3 (run_stats). CSe, C+P, SSe, S+P, LSe, L+P in percent ('-' = undefined).",
    ]
    if kind == "S":
        notes.insert(0, "SVE RUNS ARE REPORTED FOR INFORMATION ONLY; SVEB / SVE run detection is not claimed.")
    return Report(f"{prefix}_runs_{'ventricular' if kind == 'V' else 'supraventricular'}",
                  f"{what} couplet and run report",
                  "EC57 Annex A Table A.7 (line format); Tables 7 and 8 (run matrices); 4.4; A.3.5.3",
                  db_label, len(rows), notes, tables, footer)


def af_report(rows, prefix, db_label, key="af", aggregates=True, summary=None) -> Report:
    cols = [Col("Record", "str"), Col("TPs"), Col("FN"), Col("TPp"), Col("FP"), Col("ESe", "pct1"),
            Col("E+P", "pct1"), Col("DSe", "pct1"), Col("D+P", "pct1"),
            Col("Ref duration", "mss"), Col("Test duration", "mss")]
    body = []
    for r in rows:
        a = r[key]
        body.append([rec_label(r), a["TPs"], a["FN"], a["TPp"], a["FP"], a["ep_se"], a["ep_ppv"], a["dur_se"],
                     a["dur_ppv"], a["ref_af_s"], a["test_af_s"]])
    footer = []
    if aggregates:
        s = lambda k: sum(r[key][k] for r in rows)
        g = E.gross_af(rows, key)
        av = E.average_af(rows, key)
        if summary is not None:
            check_dict(g, summary[f"{key}_gross"], f"{key}_gross")
            check_dict(av, summary[f"{key}_average"], f"{key}_average")
        body.append(["Sum", s("TPs"), s("FN"), s("TPp"), s("FP"), BLANK, BLANK, BLANK, BLANK, s("ref_af_s"),
                     s("test_af_s")])
        body.append(["Gross"] + [BLANK] * 4 + [g["ep_se"], g["ep_ppv"], g["dur_se"], g["dur_ppv"], BLANK, BLANK])
        body.append(["Average"] + [BLANK] * 4 + [av["ep_se"], av["ep_ppv"], av["dur_se"], av["dur_ppv"], BLANK,
                                                  BLANK])
        footer.append(f"Overlap duration (sum): {mss(s('overlap_s'))}")
        if summary is not None and key == "af":
            ci = summary["af_gross_ci95"]
            footer.append("Record-level bootstrap 95 % limits of the gross statistics: " + ", ".join(
                f"{lab} {100 * ci[k][0]:.1f}-{100 * ci[k][1]:.1f}" if not undefined(ci[k][0]) else f"{lab} -"
                for lab, k in (("ESe", "ep_se"), ("E+P", "ep_ppv"), ("DSe", "dur_se"), ("D+P", "dur_ppv"))))
    footer.append(f"Summary of results from {len(rows)} records")
    if key == "af":
        notes = ["Reference AF = reference (AFIB rhythm segments, as the reference program epicmp scores AF (WFDB",
                 "10.7, default EC38:2007 behaviour): reference atrial flutter ((AFL) is not AF, so device AF during",
                 "flutter counts against +P. Device AF = the device's (AFIB rhythm segments. Verified record by",
                 "record against epicmp (section 5)."]
        title, sfx = "AF episode and duration report, line format", "af"
    else:
        notes = ["SUPPLEMENTARY: reference AF = atrial fibrillation OR atrial flutter ((AFIB and (AFL segments; the",
                 "AF definition of EC57 2.1). No WFDB counterpart. The primary analysis (epicmp, (AFIB only) is in",
                 "the *_af report."]
        title, sfx = "AF episode and duration report, AF-or-flutter reference (supplementary)", "af_afl"
    notes += [
        "Episode and duration comparison per 4.5 over the test period; episodes are clipped to the test period.",
        "TPs = reference episodes overlapped by device AF; FN = reference episodes not overlapped; TPp = device",
        "episodes overlapped by reference AF; FP = device episodes with no reference AF. ESe = TPs/(TPs+FN),",
        "E+P = TPp/(TPp+FP), DSe = overlap / reference AF duration, D+P = overlap / device AF duration (A.3.5.3),",
        "in percent. Durations m:ss.sss. '-' = undefined (no reference or no device AF in the record).",
    ]
    return Report(f"{prefix}_{sfx}", title, "EC57 Annex A Table A.4 (line format); 4.5; A.3.5.3", db_label,
                  len(rows), notes, [Table(cols, body)], footer)


def af_detection_report(rows, details, prefix, db_label, summary=None) -> Report:
    cols = [Col("Record", "str"), Col("Ep", "int", csv="Episode"), Col("Ref start", "mss"), Col("Ref stop", "mss"),
            Col("Duration", "sec"), Col("Ref rhythm", "str"), Col("Detected", "str"),
            Col("Time to detection", "sec"), Col("Overlap", "sec")]
    body = []
    delays = []
    for r in rows:
        for i, e in enumerate(details[(r["db"], r["rec"])]["af"]["eps"], 1):
            body.append([rec_label(r), i, e["start"], e["stop"], e["dur"], e["rhythms"],
                         "yes" if e["detected"] else "NO", e["delay"] if e["detected"] else "-", e["overlap"]])
            if e["detected"]:
                delays.append(e["delay"])
    footer = []
    nref = sum(1 for b in body)
    if delays:
        d = np.asarray(delays)
        st = dict(n=len(d), median=float(np.median(d)), p90=float(np.percentile(d, 90)), max=float(d.max()))
        if summary is not None:
            check_dict(st, summary["detection_delay_s"], "detection_delay_s")
        footer.append(f"Reference AF episodes: {nref}; detected: {len(d)}; missed: {nref - len(d)}. Time to "
                      f"detection over detected episodes: median {st['median']:.1f} s, 90th percentile "
                      f"{st['p90']:.1f} s, maximum {st['max']:.1f} s.")
    else:
        if summary is not None and summary["detection_delay_s"].get("n", 0) != 0:
            raise SystemExit("detection delay count mismatch")
        footer.append("No reference AF episodes in the test period of these records; time to detection "
                      "cannot be measured.")
    if not body:
        body.append(["(none)"] + [BLANK] * 8)
    footer.append(f"Summary of results from {len(rows)} records")
    notes = [
        "Adapted from Table A.5 (VF performance report) for AF, as A.3.5.3 requires for AF detectors: one line per",
        "reference AF episode ((AFIB, clipped to the test period). Times are from the start of the record",
        "(m:ss.sss); the test period starts at 5:00.000. Ref rhythm = reference rhythm label(s) in the episode.",
        "Time to detection = onset of the reference episode to the first device-AF sample inside it (0 if the",
        "device AF began earlier). Overlap = device AF time inside the episode (s).",
        "RETROSPECTIVE ANALYSIS: each 30-s AF decision uses neighbouring-window context of up to about 5 minutes",
        "of later signal, so these times describe a recording-analysis (Holter / patch) device, not a real-time",
        "alarm. The A.3.5.3 alarm-interval requirement applies to real-time monitoring and is not claimed.",
    ]
    return Report(f"{prefix}_af_time_to_detection", "AF time-to-detection report (per reference episode)",
                  "EC57 Annex A Table A.5 adapted to AF; A.3.5.3", db_label, len(rows), notes,
                  [Table(cols, body)], footer)


def af_false_report(rows, details, prefix, db_label, summary=None) -> Report:
    cols = [Col("Record", "str"), Col("Start", "mss"), Col("Stop", "mss"), Col("Duration", "sec"),
            Col("Ref rhythm", "str"), Col("N"), Col("S"), Col("V"), Col("F"), Col("Q")]
    body = []
    for r in rows:
        for e in details[(r["db"], r["rec"])]["af"]["false"]:
            body.append([rec_label(r), e["start"], e["stop"], e["dur"], e["rhythms"], e["N"], e["S"], e["V"],
                         e["F"], e["Q"]])
    n = len(body)
    if summary is not None and n != summary["false_af_episodes"]:
        raise SystemExit("false AF episode count mismatch")
    tot = sum(e[3] for e in body)
    if not body:
        body.append(["(none)"] + [BLANK] * 9)
    footer = [f"False AF episodes: {n}; total false AF duration: {mss(tot)}",
              f"Summary of results from {len(rows)} records"]
    notes = [
        "Adapted from Table A.6 (false VF report) for AF: every device AF episode that does not overlap reference AF",
        "((AFIB). Times from the start of the record. Ref rhythm = reference rhythm label(s) during the",
        "segment; N S V F Q = reference beats of each AAMI class inside the segment.",
    ]
    return Report(f"{prefix}_af_false_positive", "False AF report (device AF episodes with no reference AF)",
                  "EC57 Annex A Table A.6 adapted to AF; A.3.5.3", db_label, len(rows), notes,
                  [Table(cols, body)], footer)


def hr_report(rows, prefix, db_label, aggregates=True, summary=None) -> Report:
    cols = [Col("Record", "str"), Col("Mean ref HR (bpm)", "f2"), Col("RMS error (bpm)", "f2"),
            Col("RMS error (%)", "f2", csv="RMS error (% of mean ref HR)"),
            Col("Measurements"), Col("Ref measurements"), Col("Device missing")]
    body = [[rec_label(r), r["hr_ref_mean"], r["hr_rms_bpm"], r["hr_rms_pct"], r["hr_n"], r["hr_ref_n"],
             r["hr_device_missing"]] for r in rows]
    footer = []
    if aggregates:
        g = E.gross_qrs(rows)
        a = E.average_qrs(rows)
        if summary is not None:
            check_dict(g, summary["qrs_gross"], "qrs_gross")
            check_dict(a, summary["qrs_average"], "qrs_average")
        body.append(["Sum", BLANK, BLANK, BLANK, sum(r["hr_n"] for r in rows), sum(r["hr_ref_n"] for r in rows),
                     sum(r["hr_device_missing"] for r in rows)])
        body.append(["Gross", BLANK, g["hr_rms_bpm"], BLANK, BLANK, BLANK, BLANK])
        body.append(["Average", BLANK, BLANK, a["hr_rms_pct"], BLANK, BLANK, BLANK])
        if summary is not None:
            ci = summary["qrs_gross_ci95"]["hr_rms_bpm"]
            footer.append(f"Record-level bootstrap 95 % limits of the gross RMS error: {ci[0]:.2f}-{ci[1]:.2f} bpm")
    footer.append(f"Summary of results from {len(rows)} records")
    notes = [
        "Heart-rate measurement (4.3.3.1): device and reference heart rate = 60 / mean RR interval of the beats in",
        "each 30-s window of the test period (device beats vs reference beats; identical method). A window with",
        "fewer than 4 beats gives no measurement. Error = device - reference. RMS error per record in bpm and as a",
        "percentage of the record's mean reference heart rate. Measurements = windows compared; Ref measurements",
        "= windows with a reference heart rate; Device missing = windows where the reference has a heart rate but",
        "the device produced none (reported here, not included in the RMS error).",
        "Gross RMS error (bpm) = sqrt(sum of squared errors / measurements) over all records; Average RMS error (%)",
        "= mean of the record values.",
        "The firmware does not yet output a heart-rate value; the formula above is applied to the device's beats.",
    ]
    return Report(f"{prefix}_heart_rate", "Heart-rate measurement report", "EC57 4.3.3.1; A.3.5.3 (RMS heart-rate "
                  "error)", db_label, len(rows), notes, [Table(cols, body)], footer)


# ----------------------------------------------------------------------------- writers
def render_cells(t: Table) -> tuple[list[str], list[list[str]]]:
    head = [c.name for c in t.cols]
    body = [[c.txt(v) for c, v in zip(t.cols, row)] for row in t.rows]
    return head, body


def fixed_width(t: Table) -> list[str]:
    head, body = render_cells(t)
    w = [max(len(x) for x in col) for col in zip(head, *body)]
    fmt = lambda cells: "  ".join(c.ljust(w[i]) if i == 0 else c.rjust(w[i]) for i, c in enumerate(cells)).rstrip()
    lines = [fmt(head)]
    for row in body:
        if row[0] in ("Sum",):
            lines.append("")
        lines.append(fmt(row))
    return lines


def header_lines(rep: Report, meta: dict) -> list[str]:
    return [
        f"{STD} algorithm test report: {rep.title}",
        f"Device under test: {meta['device']}",
        f"Database: {rep.db_label}; {rep.n_records} records",
        f"Corresponds to: {rep.ec57}",
        f"Comparison software: {meta['comparison']}",
        f"Source: {meta['source']}",
        f"Document: {meta['doc_id']} revision {meta['revision']}, {meta['date']}; generated by "
        f"scripts/ec57_submission_report.py",
        "-" * 100,
    ]


def write_report(rep: Report, meta: dict, out: Path) -> list[Path]:
    lines = header_lines(rep, meta) + rep.notes + ["-" * 100, ""]
    for t in rep.tables:
        if t.caption:
            lines.append(t.caption)
            lines.append("")
        lines += fixed_width(t)
        lines.append("")
    lines += rep.footer
    paths = [out / f"{rep.key}.txt"]
    paths[0].write_text("\n".join(lines) + "\n")
    for t in rep.tables:
        p = out / (f"{rep.key}_{t.csv_suffix}.csv" if t.csv_suffix else f"{rep.key}.csv")
        with p.open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow([c.csv_name for c in t.cols])
            for row in t.rows:
                w.writerow([c.csvv(v) for c, v in zip(t.cols, row)])
        paths.append(p)
    return paths


# ----------------------------------------------------------------------------- key statistics table
KEY_STATS = [  # (label, summary gross key, field, ci key, average key, claimed)
    ("QRS sensitivity", "beat_gross", "qrs_se", "beat_gross_ci95", "beat_average", "evaluated"),
    ("QRS positive predictivity", "beat_gross", "qrs_ppv", "beat_gross_ci95", "beat_average", "evaluated"),
    ("VEB sensitivity", "beat_gross", "veb_se", "beat_gross_ci95", "beat_average", "evaluated"),
    ("VEB positive predictivity", "beat_gross", "veb_ppv", "beat_gross_ci95", "beat_average", "evaluated"),
    ("VEB false positive rate", "beat_gross", "veb_fpr", "beat_gross_ci95", "beat_average", "evaluated"),
    ("SVEB sensitivity", "beat_gross", "sveb_se", "beat_gross_ci95", "beat_average", "information only"),
    ("SVEB positive predictivity", "beat_gross", "sveb_ppv", "beat_gross_ci95", "beat_average", "information only"),
    ("SVEB false positive rate", "beat_gross", "sveb_fpr", "beat_gross_ci95", "beat_average", "information only"),
    ("AF episode sensitivity", "af_gross", "ep_se", "af_gross_ci95", "af_average", "evaluated"),
    ("AF episode positive predictivity", "af_gross", "ep_ppv", "af_gross_ci95", "af_average", "evaluated"),
    ("AF duration sensitivity", "af_gross", "dur_se", "af_gross_ci95", "af_average", "evaluated"),
    ("AF duration positive predictivity", "af_gross", "dur_ppv", "af_gross_ci95", "af_average", "evaluated"),
    ("VE couplet sensitivity", "runs_v_gross", "couplet_se", None, "runs_v_average", "evaluated"),
    ("VE couplet positive predictivity", "runs_v_gross", "couplet_ppv", None, "runs_v_average", "evaluated"),
    ("VE short-run sensitivity", "runs_v_gross", "short_se", None, "runs_v_average", "evaluated"),
    ("VE short-run positive predictivity", "runs_v_gross", "short_ppv", None, "runs_v_average", "evaluated"),
    ("VE long-run sensitivity", "runs_v_gross", "long_se", None, "runs_v_average", "evaluated"),
    ("VE long-run positive predictivity", "runs_v_gross", "long_ppv", None, "runs_v_average", "evaluated"),
    ("% beats missed during shutdown", "beat_gross", "pct_beats_missed_shutdown", "beat_gross_ci95",
     "beat_average", "evaluated"),
]


def key_stats_report(summary: dict) -> Report:
    cols = [Col("Database", "str"), Col("Statistic", "str"), Col("Status", "str"), Col("Gross", "pct"),
            Col("CI95 low", "pct"), Col("CI95 high", "pct"), Col("Average", "pct")]
    body = []
    for sk, _, _, _ in DBS:
        s = summary[sk]
        for lab, gk, f, ck, ak, cl in KEY_STATS:
            ci = s[ck][f] if ck else ("n/c", "n/c")
            body.append([sk, lab, cl, s[gk][f], ci[0], ci[1], s[ak][f]])
        ci = s["qrs_gross_ci95"]["hr_rms_bpm"]
    hcols = [Col("Database", "str"), Col("Statistic", "str"), Col("Status", "str"), Col("Gross", "f2"),
             Col("CI95 low", "f2"), Col("CI95 high", "f2"), Col("Average", "f2")]
    hbody = []
    for sk, _, _, _ in DBS:
        s = summary[sk]
        ci = s["qrs_gross_ci95"]["hr_rms_bpm"]
        hbody.append([sk, "RMS heart-rate error (gross bpm; average % of mean ref HR)", "evaluated",
                      s["qrs_gross"]["hr_rms_bpm"], ci[0], ci[1], s["qrs_average"]["hr_rms_pct"]])
    notes = [
        "Key gross and average statistics per database, in percent, with record-level bootstrap 95 % confidence",
        "limits of the gross statistic (A.3.5.1; 2000 resamples, seed 0, as computed by the evaluation).",
        "n/c = bootstrap limits not computed by the evaluation for that statistic. '-' = undefined.",
        "Status: 'evaluated' = function evaluated against EC57 (no acceptance criteria; see section 8 of the PDF);",
        "'information only' = reported for information, no claim (SVEB).",
    ]
    return Report("summary_key_statistics", "Summary of key statistics",
                  "EC57 A.3.5.1 (gross / average statistics, bootstrap limits); Tables 1 and 2",
                  " and ".join(f"{sk} ({summary[sk]['n_records']} records)" for sk, _, _, _ in DBS),
                  sum(summary[sk]["n_records"] for sk, _, _, _ in DBS), notes,
                  [Table(cols, body), Table(hcols, hbody, "Heart rate (values in bpm / %)", "heart_rate")])


# ----------------------------------------------------------------------------- environment / identification
def pkg_versions() -> dict:
    out = {}
    for p in ("numpy", "scipy", "wfdb", "lightgbm", "scikit-learn", "reportlab"):
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = "not installed"
    return out


def git_info() -> dict:
    def run(*a):
        try:
            return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True,
                                  check=True).stdout.strip()
        except Exception:
            return ""
    head = run("rev-parse", "HEAD")
    eval_paths = ["src/afib_detect/ec57.py", "scripts/train_ec57_v3.py", "results/ec57/ec57_results_v3.json",
                  "results/ec57/model_v3.json", "results/beatclass_v3/model.json", "firmware/beatdet/beatdet.c",
                  "scripts/wfdb_crosscheck.py", "results/ec57/wfdb_crosscheck.json"]
    dirty = run("status", "--porcelain", "--", *eval_paths)
    return dict(head=head or "unknown", eval_files_clean=(dirty == ""), dirty=dirty)


# ----------------------------------------------------------------------------- PDF
def build_pdf(path: Path, ctx: dict, reports: list[tuple[str, list[Report]]], inputs: list[tuple[str, str, str]],
              outputs: list[tuple[str, str]]):
    from reportlab import rl_config
    rl_config.invariant = 1          # reproducible PDF bytes (fixed creation date / ID)
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import landscape, letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.pdfbase.pdfmetrics import stringWidth
    from reportlab.pdfgen import canvas as rl_canvas
    from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, KeepTogether, NextPageTemplate,
                                    PageBreak, PageTemplate, Paragraph, Spacer, Table as RLTable, TableStyle)

    meta = ctx["meta"]
    ss = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.2, leading=12,
                          spaceAfter=4, alignment=TA_LEFT)
    small = ParagraphStyle("small", parent=body, fontSize=7.6, leading=9.4, spaceAfter=2)
    mono_note = ParagraphStyle("mono", parent=body, fontName="Courier", fontSize=6.6, leading=7.8, spaceBefore=0,
                               spaceAfter=0)
    bullet = ParagraphStyle("bullet", parent=body, leftIndent=12, bulletIndent=2)
    h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=13.5, leading=17,
                        spaceBefore=8, spaceAfter=6)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=11, leading=14,
                        spaceBefore=8, spaceAfter=4)
    h3 = ParagraphStyle("h3", parent=ss["Heading3"], fontName="Helvetica-Bold", fontSize=9.5, leading=12,
                        spaceBefore=6, spaceAfter=3)
    title_st = ParagraphStyle("title", parent=h1, fontSize=17, leading=22, spaceAfter=12)

    M = 0.6 * inch
    HDR = 0.45 * inch
    PW, PH = letter
    LW, LH = landscape(letter)
    overflow = []

    class NumberedCanvas(rl_canvas.Canvas):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self._saved = []

        def showPage(self):
            self._saved.append(dict(self.__dict__))
            self._startPage()

        def save(self):
            n = len(self._saved)
            for st in self._saved:
                self.__dict__.update(st)
                self._decorate(n)
                super().showPage()
            super().save()

        def _decorate(self, n):
            w, h = self._pagesize
            self.saveState()
            self.setFont("Helvetica", 7.2)
            self.setFillColor(colors.black)
            self.drawString(M, h - 0.42 * inch, f"Document {meta['doc_id']}  |  Revision {meta['revision']}  |  "
                                                f"Date {meta['date']}")
            self.drawRightString(w - M, h - 0.42 * inch, "EC57 Algorithm Test Report - device v3")
            self.setLineWidth(0.4)
            self.line(M, h - 0.47 * inch, w - M, h - 0.47 * inch)
            self.line(M, 0.5 * inch, w - M, 0.5 * inch)
            self.drawString(M, 0.36 * inch, "Generated by scripts/ec57_submission_report.py from frozen results; "
                                            "do not edit by hand.")
            self.drawRightString(w - M, 0.36 * inch, f"Page {self._pageNumber} of {n}")
            self.restoreState()

    doc = BaseDocTemplate(str(path), pagesize=letter, leftMargin=M, rightMargin=M, topMargin=M + HDR * 0.3,
                          bottomMargin=M, title=DOC_TITLE, author="", subject="EC57 algorithm test report",
                          creator="scripts/ec57_submission_report.py")
    pf = Frame(M, M, PW - 2 * M, PH - 2 * M - 0.1 * inch, id="p")
    lf = Frame(M, M, LW - 2 * M, LH - 2 * M - 0.1 * inch, id="l")
    doc.addPageTemplates([PageTemplate("portrait", [pf], pagesize=letter),
                          PageTemplate("landscape", [lf], pagesize=landscape(letter))])
    PORT_W = PW - 2 * M - 12
    LAND_W = LW - 2 * M - 12

    def P(t, st=body):
        return Paragraph(t, st)

    def bullets(items, st=bullet):
        return [Paragraph(x, st, bulletText="\u2022") for x in items]

    def kv_table(rows, widths, font=7.6):
        data = [[Paragraph(str(a), ParagraphStyle("k", parent=small, fontName="Helvetica-Bold", fontSize=font,
                                                  leading=font + 2)),
                 Paragraph(str(b), ParagraphStyle("v", parent=small, fontSize=font, leading=font + 2))]
                for a, b in rows]
        t = RLTable(data, colWidths=widths)
        t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("BACKGROUND", (0, 0), (0, -1), colors.whitesmoke),
                               ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                               ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
        return t

    def data_table(t: Table, avail: float, name: str, font=6.8):
        head, rows = render_cells(t)
        while True:
            pad = 5.0
            w = [max(stringWidth(x, "Courier-Bold" if i == 0 else "Courier", font) for i, x in enumerate(col)) + pad
                 for col in zip(head, *rows)]
            w = [max(stringWidth(c, "Courier-Bold", font) + pad, x) for c, x in zip(head, w)]
            if sum(w) <= avail or font <= 5.0:
                break
            font -= 0.2
        if sum(w) > avail:
            overflow.append((name, sum(w), avail))
        data = [head] + rows
        st = [("FONT", (0, 0), (-1, -1), "Courier", font), ("FONT", (0, 0), (-1, 0), "Courier-Bold", font),
              ("ALIGN", (1, 0), (-1, -1), "RIGHT"), ("ALIGN", (0, 0), (0, -1), "LEFT"),
              *[("ALIGN", (j, 0), (j, -1), "LEFT") for j, c in enumerate(t.cols) if c.kind == "str"],
              ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black), ("LINEABOVE", (0, 0), (-1, 0), 0.5, colors.black),
              ("LINEBELOW", (0, -1), (-1, -1), 0.5, colors.black),
              ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
              ("TOPPADDING", (0, 0), (-1, -1), 0.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 0.6)]
        if t.row_header:
            st += [("FONT", (0, 1), (0, -1), "Courier-Bold", font), ("GRID", (0, 0), (-1, -1), 0.25, colors.grey)]
        for i, r in enumerate(rows, 1):
            if r[0] == "Sum":
                st.append(("LINEABOVE", (0, i), (-1, i), 0.4, colors.black))
            if r[0] in ("Sum", "Gross", "Average"):
                st.append(("FONT", (0, i), (-1, i), "Courier-Bold", font))
            elif i % 2 == 0 and not t.row_header:
                st.append(("BACKGROUND", (0, i), (-1, i), colors.Color(0.95, 0.95, 0.95)))
        tb = RLTable(data, colWidths=w, repeatRows=1, hAlign="LEFT")
        tb.setStyle(TableStyle(st))
        return tb

    def esc(s: str) -> str:
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    s = ctx["summary"]
    m3, m2, m1, bc, dc = ctx["model"], ctx["model_v2"], ctx["model_v1"], ctx["beatclass"], ctx["devcorr"]
    xc = ctx["xcheck"]
    story = []

    # ---------------------------------------------------------------- title page
    story += [Spacer(1, 0.6 * inch), P(esc(DOC_TITLE), title_st)]
    story.append(kv_table([
        ("Document ID", meta["doc_id"]), ("Revision", meta["revision"]), ("Date", meta["date"]),
        ("Standard", f"{STD}, Testing and reporting performance results of cardiac rhythm and ST-segment "
                     f"measurement algorithms"),
        ("Device under test", esc(meta["device"])),
        ("Test databases", f"MIT-BIH Arrhythmia Database ({s['MIT-BIH']['n_records']} records, paced records "
                           f"excluded from aggregates); NST Database ({s['NST']['n_records']} records)"),
        ("Source of all results", esc(meta["source"])),
        ("Generated by", "scripts/ec57_submission_report.py (all numbers computed from the frozen results; "
                         "none typed by hand)"),
        ("Repository commit at generation", ctx["git"]["head"] + (
            "" if ctx["git"]["eval_files_clean"] else " (WARNING: evaluation files differ from this commit)")),
        ("Status", "Engineering test report for review. Not approved until the signature block (section 9) "
                   "is completed."),
    ], [1.7 * inch, PORT_W - 1.7 * inch], font=8.4))
    story.append(Spacer(1, 0.25 * inch))
    story.append(P("<b>Contents</b>", h3))
    story += bullets(["1 Purpose and scope", "2 Device under test identification",
                      "3 Standard and test protocol", "4 Test data and training / test separation",
                      "5 Deviations, limitations and disclosures", "6 Results summary",
                      "7 Detailed reports (EC57 Annex A layouts)", "8 Conclusion", "9 Signatures",
                      "Appendix A: Paced MIT-BIH records (EC57 3.1.2)",
                      "Appendix B: File list and SHA-256 checksums"], small)
    story.append(PageBreak())

    # ---------------------------------------------------------------- 1 purpose
    story.append(P("1 Purpose and scope", h1))
    story.append(P(
        f"This report presents the results of testing the automated ECG analysis algorithm of the device under "
        f"test (section 2) according to {STD}. It covers the algorithm only, evaluated on the standard reference "
        f"databases with the comparison methods of EC57 clauses 4.3 (beat-by-beat), 4.4 (run-by-run) and 4.5 "
        f"(AF episode and duration), and reports the statistics of Annex A.3.5 in the layouts of Annex A "
        f"(Tables A.2 to A.7, Tables 7 and 8)."))
    story.append(P("Functions evaluated:"))
    story += bullets([
        "AF detection (EC57 Table 2): AF episode onset / offset; episode and duration sensitivity and positive "
        "predictivity; time to detection; false AF episodes.",
        "QRS detection, heart-rate measurement and shutdown statistics (EC57 Table 1).",
        "VEB detection and ventricular couplets / runs (EC57 Table 1): the device labels every detected beat N, "
        "S or V.",
        "SVEB detection and supraventricular runs: reported for information only; <b>not claimed</b>.",
    ])
    story.append(P("Out of scope: VF detection, HRV, ST-segment measurement, LBBB / RBBB as separate classes, "
                   "pacemaker analysis, device-level (hardware, electrical safety, EMC) testing and clinical "
                   "performance. EC57 (1.1) itself notes that database results are uncertain indicators of "
                   "performance in clinical settings."))

    # ---------------------------------------------------------------- 2 device
    story.append(P("2 Device under test identification", h1))
    op = m3["operating_point"]
    rows2 = [
        ("Device / algorithm", "Single-lead AF detector with N / S / V beat classification (v3)"),
        ("AF model name", m3["name"]), ("AF model version", str(m3["version"])),
        ("AF model file", f"{m3['model_file']}"),
        ("AF model SHA-256", f"{m3['model_sha256']} ({ctx['hash_check']['model']})"),
        ("Beat detector source", f"{BEATDET_SRC.relative_to(ROOT).as_posix()}"),
        ("Beat detector SHA-256", f"{m3['beatdet_sha256']} ({ctx['hash_check']['beatdet']})"),
        ("Beat classifier specification", f"{m3['beatclass_spec']}, SHA-256 {m3['beatclass_spec_sha256']} "
                                          f"({ctx['hash_check']['bc_spec']})"),
    ]
    for c in sorted(m3["beatclass_models"], key="VSFQ".index):
        mm = m3["beatclass_models"][c]
        thr = m3["beatclass_thresholds"][c]
        rows2.append((f"Beat classifier model {c}", f"{mm['file']}, SHA-256 {mm['sha256']} "
                                                    f"({ctx['hash_check']['bc_' + c]}); decision threshold "
                                                    f"{thr}" + (" (class disabled: threshold above 1)"
                                                                if thr > 1 else "")))
    rows2.append(("Beat classifier decision", esc(bc["decision"])))
    rows2 += [
        ("Sampling rate / window", f"{m3['fs']} Hz; {m3['window_s']}-s analysis windows; context scales "
                                   f"{', '.join('+/-' + str(x) for x in m3['context_scales'])} windows"),
        ("Input features", f"{len(m3['feature_names'])} per window (RR / HRV, P-wave, QRS morphology and "
                           f"beat-class fractions)"),
        ("Frozen operating point", f"smoothing +/-{op['k']} windows; hysteresis: AF starts when the window AF "
                                   f"probability reaches {op['on']} and continues while it stays at or above "
                                   f"{op['off']}; minimum AF episode {op['min_af']} window(s); non-AF gaps shorter "
                                   f"than {op['min_gap']} windows filled (base threshold {op['thr']}, the centre "
                                   f"of the hysteresis search, is not used in the decision)"),
        ("Selection", esc(m3["selection"])),
        ("Superseded version (v2)", f"{m2['name']}, SHA-256 {m2['model_sha256']}, threshold "
                                    f"{m2['operating_point']['thr']}; v2 beat classifier (results/beatclass/). "
                                    f"Its report (docs/regulatory/EC57_REPORT_v2.md) and submission package (git "
                                    f"commit 7658de1) are kept as the record."),
        ("Superseded version (v1)", f"{m1['name']}, SHA-256 {m1['model_sha256']}, threshold "
                                    f"{m1['operating_point']['thr']}. v1 output every beat as N "
                                    f"(docs/regulatory/EC57_REPORT.md)."),
    ]
    story.append(kv_table(rows2, [1.6 * inch, PORT_W - 1.6 * inch]))
    story.append(Spacer(1, 4))
    story.append(P("The hash checks in brackets were made by this script at report generation against the files "
                   "in the repository. The evaluation itself refuses to run if the model, beat-classifier models or "
                   "beat-detector source differ from the frozen SHA-256 values (scripts/train_ec57_v3.py).", small))

    # ---------------------------------------------------------------- 3 protocol
    story.append(P("3 Standard and test protocol", h1))
    paced = ", ".join(sorted(ctx["paced_recs"]))
    story += bullets([
        f"<b>Test sets (3.1, 3.2.5, A.3.1):</b> MIT-BIH Arrhythmia Database, {s['MIT-BIH']['n_records']} records "
        f"(Table A.1; paced records {paced} excluded from all aggregates and reported per record in Appendix A, "
        f"3.1.2, because the device has no pace-artifact detection or enhancement hardware); NST Database, "
        f"{s['NST']['n_records']} records ({', '.join(ctx['nst_recs'])}); the noise-only records bw, em and ma are "
        f"not test records.",
        f"<b>Learning period (3.1.1):</b> the first {E.LEARNING_S / 60:.0f} minutes of each record are not scored; "
        f"the whole remainder of the record is the test period.",
        "<b>Lead (3.4):</b> the first signal of each record (MLII, except MIT-BIH 114 where the first signal is V5); "
        "single-lead analysis.",
        "<b>Signal presentation (4.1):</b> each record is presented continuously from first to last sample, "
        "resampled from 360 Hz to the device rate by polyphase resampling; no other filtering or gain change "
        "outside the device; no AGC.",
        "<b>Test annotation files (4.2):</b> the device output is written as WFDB annotation files "
        "(results/ec57/annotations_v3/): one beat annotation (N, S or V) per detected beat and rhythm-change "
        "annotations (AFIB / (N). The reference .atr files are used unaltered.",
        f"<b>Beat-by-beat comparison (4.3.2):</b> {E.MATCH_S * 1000:.0f} ms match window, the 4.3.2 pairing rule, "
        "O / X pseudo-beats, test beats inside reference VF segments not counted; reference symbols mapped to AAMI "
        "classes N / S / V / F / Q as WFDB bxb does (escape beats e, j, n are S, EC57 4.2; section 7, matrix "
        "report).",
        "<b>Heart rate (4.3.3.1):</b> 60 / mean RR per 30-s window of device beats vs reference beats; RMS error.",
        "<b>Run-by-run comparison (4.4):</b> VE and SVE run sensitivity and positive-predictivity matrices "
        "(Tables 7, 8); couplet, short-run and long-run statistics (A.3.5.3); computed exactly as WFDB rxr, "
        "including its treatment of AF / AFL segments (beats inside AF count as SVEBs).",
        "<b>AF comparison (4.5):</b> episode (overlap criterion) and duration Se / +P, time to detection and false "
        "AF episodes, as WFDB epicmp scores them: reference AF = (AFIB segments; reference atrial flutter is not "
        "AF. Results with reference AF = AFIB or AFL (EC57 2.1) are given as a supplement.",
        "<b>Aggregates (A.3.5.1):</b> gross (pooled counts / durations) and average (mean of defined record values) "
        "statistics; record-level bootstrap 95 % confidence limits of gross statistics (2000 resamples, seed 0).",
        f"<b>Comparison software:</b> src/afib_detect/ec57.py, a Python implementation of the bxb / rxr / epicmp "
        f"comparisons (the run comparison is a port of rxr.c), unit-tested by tests/test_ec57.py and cross-checked "
        f"against the WFDB {esc(xc['wfdb_version'])} programs on all {xc['n_records']} test records with "
        f"{xc['n_primary_mismatch']} differences (section 5).",
        f"<b>Test environment (3.3):</b> host computer, {esc(ctx['env']['platform'])}, Python "
        f"{ctx['env']['python']}; " + ", ".join(f"{k} {v}" for k, v in ctx["env"]["pkgs"].items()) +
        " (versions present at report generation; the evaluation environment is disclosed in "
        "docs/regulatory/EC57_DISCLOSURES.md). The beat detector is C code compiled on the host; feature "
        "extraction and classifiers ran in Python. Multi-patient monitoring: not applicable.",
    ])

    # ---------------------------------------------------------------- 4 data separation
    story.append(P("4 Test data and training / test separation", h1))
    tr_af = m3["training_subjects"]
    tr_bc = bc["training_subjects"]
    bcb = bc["training_beats"]["clean"]
    count_by_db = lambda subs: ", ".join(f"{d} {sum(1 for x in subs if x.split('/')[0] == d)}"
                                         for d in sorted({x.split('/')[0] for x in subs}))
    story += bullets([
        f"<b>AF model:</b> trained and tuned on {', '.join(m3['training_databases'])} only "
        f"({len(tr_af)} subjects: {count_by_db(tr_af)}; {m3['training_windows']} training windows). "
        f"Noise augmentation used NST noise recordings {', '.join(m3['augmentation_noise'])} only; em (the noise "
        f"source of the NST test records) was excluded.",
        f"<b>Beat classifier:</b> trained on {', '.join(bc['training_databases'])} ({len(tr_bc)} subjects: "
        f"{count_by_db(tr_bc)}; clean-signal beats N {bcb['N']}, S {bcb['S']}, V {bcb['V']}, F {bcb['F']}, "
        f"Q {bcb['Q']}; at most {bc['caps']['N']['clean']} N beats per record and condition; noise augmentation "
        f"with {', '.join(bc['noise_augmentation']['records'])} only). Classes trained: "
        f"{' / '.join(bc['classes'])}.",
        f"<b>Overlap with the test sets:</b> training subjects drawn from mitdb or nstdb: "
        f"{ctx['overlap_count']} (checked by this script). NST records contain the ECG of MIT-BIH subjects 118 "
        "and 119; the evaluation refuses to run if any test record's source subject is in training.",
        "<b>Not fully independent (design history):</b> the beat-detector tunables, the AF feature set, the 30-s "
        "window, the context scales and the LightGBM hyperparameters were fixed earlier in development in "
        "experiments whose training and selection data included MIT-BIH Arrhythmia records. The model weights "
        "and operating point were fitted on the training databases above only.",
        "<b>Test set re-use:</b> the v3 device was designed after the v1 and v2 results on this same test set had "
        "been seen. The v3 changes (beat classifier v3, AF hysteresis) were developed and selected by nested "
        "cross-validation on training data only, but the test set is no longer untouched.",
    ])

    # ---------------------------------------------------------------- 5 deviations
    story.append(P("5 Deviations, limitations and disclosures", h1))
    story.append(P("The following items are disclosed so that a reviewer can judge the evidential weight of "
                   "these results. Items marked <b>outstanding</b> are open work."))
    dev_items = [
        f"<b>Comparison software (4.2).</b> All comparisons were computed by a Python implementation "
        f"(src/afib_detect/ec57.py) of WFDB bxb, rxr and epicmp, covered by unit tests (tests/test_ec57.py). The "
        f"same device annotation files were re-scored with the reference WFDB {esc(xc['wfdb_version'])} C programs "
        f"bxb, rxr and epicmp (scripts/wfdb_crosscheck.py; docs/regulatory/WFDB_CROSSCHECK.md): "
        f"{xc['n_compared']} of {xc['n_records']} records compared, {xc['n_primary']} statistics, "
        f"<b>{xc['n_primary_mismatch']} differences</b> (counts exact; printed percentages within the last "
        f"printed digit). The cross-check found and led to the correction of two definitions: escape beats "
        f"(e, j, n) are now class S, and the run comparison follows rxr's treatment of AF segments. mxm was not "
        f"run (the device files carry no heart-rate measurement annotations). WFDB was built from source "
        f"(tag 10.7.0, github.com/bemoody/wfdb) because the PhysioNet download was unavailable.",
        "<b>AHA database not tested.</b> EC57 Table 1 requires QRS detection, heart rate, VEB and shutdown "
        "results on the AHA database as well. The AHA database was not available; this requirement is "
        "<b>outstanding</b>. CU and ESC databases were not used (no VF or ST claim).",
        "<b>Design history with MIT-BIH.</b> Design choices predating this evaluation (beat-detector tunables, "
        "feature set, window length, context scales, hyperparameters) were made in experiments that used "
        "MIT-BIH records (section 4). The MIT-BIH results are therefore not a fully independent test of those "
        "choices.",
        "<b>v3 designed after v1 and v2 results were seen.</b> v1 and v2 (superseded) were evaluated on the same "
        "test set; the v3 design was motivated by those results. Confirmation on data not used before may be "
        "expected.",
        "<b>SVEB not claimed.</b> SVEB and SVE-run statistics are reported for information only.",
        "<b>LBBB / RBBB reported as N.</b> Bundle-branch-block beats are AAMI class N and the device outputs them "
        "as N; there is no LBBB / RBBB claim. The beat-labelled training databases contain no LBBB beats.",
        f"<b>Device correlation on target hardware outstanding (3.3).</b> A host-compiler correlation of the C "
        f"feature extraction and classifier was done for <b>v1 only</b> ({dc['model']}): "
        f"{dc['records_bit_identical_features']} of {len(dc['records'])} records with bit-identical features, "
        f"{dc['total_decision_flips']} AF decision flips in {dc['total_windows']} windows, host "
        f"{esc(dc['host'])}. For v3 the beat classifier and the additional features are not yet ported to C, "
        f"and no test on the target hardware has been done.",
        "<b>Retrospective (non-causal) analysis.</b> Each AF decision uses neighbouring-window context of up to "
        "about 5 minutes of later signal. Results apply to recording analysis (Holter / patch), not real-time "
        "alarms; time to detection is reported for this retrospective output.",
        "<b>Heart-rate output.</b> The firmware does not yet output a heart rate; the disclosed formula was applied "
        "to the device's beat annotations.",
        "<b>Implementation choices:</b> reference AF = (AFIB only, as epicmp (EC57 2.1 includes atrial flutter; "
        "AF-or-AFL results are given as a supplement); episodes are clipped to the test period; escape beats "
        "(e, j, n) are class S as in EC57 4.2 and WFDB bxb; % N and S missed during shutdown uses all reference N "
        "and S beats as denominator; SVE runs inside AF / AFL follow rxr (the device's own AF segments included). "
        "The beat classifier itself was trained with escape beats as N (de Chazal convention), so escape beats "
        "it labels N count as missed SVEBs.",
        "<b>Acceptance criteria.</b> EC57 defines test and reporting methods, not pass / fail limits. No acceptance "
        "criteria were pre-specified for this report.",
    ]
    story += bullets(dev_items)

    # ---------------------------------------------------------------- 6 results summary
    story.append(NextPageTemplate("landscape"))
    story.append(PageBreak())
    story.append(P("6 Results summary", h1))
    story.append(P("Gross and average statistics per database (percent; RMS heart-rate error in bpm and percent), "
                   "with record-level bootstrap 95 % confidence limits of the gross statistics. '-' = undefined "
                   "(for NST there is no reference AF, so AF sensitivity is undefined, and the device produced no "
                   "AF, so AF positive predictivity is undefined). n/c = limits not computed in the evaluation.",
                   small))
    ks = ctx["key_report"]
    story.append(data_table(ks.tables[0], LAND_W, "key statistics", font=7.2))
    story.append(Spacer(1, 6))
    story.append(data_table(ks.tables[1], LAND_W, "key statistics hr", font=7.2))
    story.append(Spacer(1, 6))
    for sk, _, _, _ in DBS:
        story.append(P(esc(ctx["af_text"][sk]), small))

    # ---------------------------------------------------------------- 7 detailed
    story.append(PageBreak())
    story.append(P("7 Detailed reports (EC57 Annex A layouts)", h1))
    story.append(P("Each report below is also delivered as a fixed-width text file and a CSV file (Appendix B). "
                   "Headers and notes state the EC57 table each report corresponds to and define every column.",
                   small))
    sec = 0
    for group, reps in reports:
        if group.startswith("Appendix"):
            continue
        sec += 1
        story.append(CondPageBreak(3 * inch))
        story.append(P(f"7.{sec} {esc(group)}", h2))
        for j, rep in enumerate(reps, 1):
            head = [P(f"7.{sec}.{j} {esc(rep.title)}", h3),
                    P(f"<b>Corresponds to:</b> {esc(rep.ec57)}. <b>Database:</b> {esc(rep.db_label)}; "
                      f"{rep.n_records} records.", small)]
            head.append(P("<br/>".join(esc(x).replace("  ", "&nbsp;&nbsp;") for x in rep.notes), mono_note))
            head.append(Spacer(1, 3))
            first = True
            for t in rep.tables:
                elems = []
                if t.caption and len(rep.tables) > 1:
                    elems.append(P(f"<i>{esc(t.caption)}</i>", small))
                elems.append(data_table(t, LAND_W, rep.key))
                short = len(t.rows) <= 20
                if first and short:
                    story.append(KeepTogether(head + elems))
                    first = False
                elif first:
                    story.append(KeepTogether(head + elems[:-1]))
                    story.append(elems[-1])
                    first = False
                else:
                    story.append(KeepTogether(elems))
                story.append(Spacer(1, 3))
            for x in rep.footer:
                story.append(P(esc(x), small))
            story.append(Spacer(1, 8))

    # ---------------------------------------------------------------- 8 conclusion
    story.append(NextPageTemplate("portrait"))
    story.append(PageBreak())
    story.append(P("8 Conclusion", h1))
    story.append(P(
        "This report documents the performance of the device v3 algorithm on the MIT-BIH Arrhythmia and NST "
        "databases, computed and presented as EC57 specifies. The conclusion is descriptive only. EC57 defines "
        "how algorithm performance is tested and reported; it does not define pass / fail criteria, and no "
        "acceptance criteria were pre-specified. This report therefore makes <b>no claim of compliance, "
        "acceptance or regulatory (FDA) readiness</b>."))
    story.append(P(f"The principal results (gross, MIT-BIH, {s['MIT-BIH']['n_records']} records) are in section 6. Before these results can "
                   "support a submission, at least the outstanding items of section 5 must be addressed: AHA "
                   "database testing and device correlation on the target hardware for v3. docs/regulatory/REGULATORY_GAPS.md lists the remaining device-level, "
                   "quality-system and clinical evidence."))

    # ---------------------------------------------------------------- 9 signatures
    story.append(P("9 Signatures", h1))
    story.append(P("To be completed by the responsible persons. Left blank intentionally by the generating "
                   "script.", small))
    sig = [["Role", "Name", "Signature", "Date"]] + [[r, "", "", ""] for r in
                                                     ("Prepared by", "Reviewed by", "Approved by")]
    t = RLTable(sig, colWidths=[1.3 * inch, 2.2 * inch, 2.3 * inch, 1.4 * inch], rowHeights=[16, 34, 34, 34])
    t.setStyle(TableStyle([("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8.5), ("FONT", (0, 1), (-1, -1),
                                                                                "Helvetica", 8.5),
                           ("GRID", (0, 0), (-1, -1), 0.5, colors.black), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    story.append(t)

    # ---------------------------------------------------------------- Appendix A paced
    story.append(NextPageTemplate("landscape"))
    story.append(PageBreak())
    story.append(P("Appendix A: Paced MIT-BIH records (EC57 3.1.2)", h1))
    story.append(P(f"Records {paced} are paced. The device has no pace-artifact detection or enhancement hardware "
                   "and is not intended for paced patients, so EC57 3.1.2 requires these records to be tested and "
                   "reported record by record. They are excluded from every aggregate statistic in this report.",
                   small))
    for group, reps in reports:
        if not group.startswith("Appendix"):
            continue
        for j, rep in enumerate(reps, 1):
            elems = [P(f"A.{j} {esc(rep.title)}", h3), P(f"<b>Corresponds to:</b> {esc(rep.ec57)}.", small)]
            for tt in rep.tables:
                elems.append(data_table(tt, LAND_W, rep.key))
            elems += [P(esc(x), small) for x in rep.footer]
            story.append(KeepTogether(elems))
            story.append(Spacer(1, 6))

    # ---------------------------------------------------------------- Appendix B files
    story.append(NextPageTemplate("portrait"))
    story.append(PageBreak())
    story.append(P("Appendix B: File list and SHA-256 checksums", h1))
    story.append(P("Input files (frozen results, device artefacts and comparison software):", h3))
    fst = ParagraphStyle("f", parent=small, fontName="Courier", fontSize=6.4, leading=7.8)
    fdata = [[P("<b>File</b>", small), P("<b>Role</b>", small), P("<b>SHA-256</b>", small)]] + [
        [Paragraph(esc(a), fst), Paragraph(esc(r), ParagraphStyle("r", parent=small, fontSize=6.6, leading=8)),
         Paragraph(h, fst)] for a, r, h in inputs]
    ft = RLTable(fdata, colWidths=[2.35 * inch, 1.75 * inch, PORT_W - 4.1 * inch], repeatRows=1)
    ft.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.25, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                            ("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 1)]))
    story.append(ft)
    story.append(P("Generated report files (docs/regulatory/submission/). The SHA-256 of this PDF itself, and of "
                   "README.md, are in MANIFEST.sha256 (a file cannot contain its own checksum).", h3))
    gdata = [[P("<b>File</b>", small), P("<b>SHA-256</b>", small)]] + [
        [Paragraph(esc(a), fst), Paragraph(h, fst)] for a, h in outputs]
    gt = RLTable(gdata, colWidths=[3.0 * inch, PORT_W - 3.0 * inch], repeatRows=1)
    gt.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.25, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                            ("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 1)]))
    story.append(gt)

    doc.build(story, canvasmaker=NumberedCanvas)
    if overflow:
        raise SystemExit(f"PDF tables wider than the frame: {overflow}")


# ----------------------------------------------------------------------------- README
FILE_DOCS = [  # (suffix pattern, description, EC57 reference)
    ("_bxb_beat_by_beat", "Beat-by-beat line-format report (QRS, VEB), bxb style", "Table A.2, A.2.1; A.3.5.2"),
    ("_bxb_sveb", "SVEB line-format report (information only, not claimed)", "A.3.5.2 (layout after Table A.2)"),
    ("_beat_matrix", "Gross full summary matrix; *_condensed.csv = 11-element matrix", "Table A.2.2, A.2.1"),
    ("_shutdown", "Shutdown report", "Table A.3; A.3.5.2"),
    ("_runs_ventricular", "VE couplet and run report, rxr style; *_table7/8 CSV = run matrices",
     "Table A.7; Tables 7, 8; 4.4"),
    ("_runs_supraventricular", "SVE couplet and run report (information only); *_table7/8 CSV = run matrices",
     "Table A.7; Tables 7, 8; 4.4"),
    ("_af", "AF episode and duration report, epicmp style (reference AF = AFIB, as epicmp)", "Table A.4; 4.5"),
    ("_af_afl", "Supplementary AF report, reference AF = AFIB or AFL (EC57 2.1)", "Table A.4; 4.5"),
    ("_af_time_to_detection", "Per reference AF episode: start, stop, detected, time to detection",
     "Table A.5 adapted to AF; A.3.5.3"),
    ("_af_false_positive", "Per false device AF episode: start, stop, duration, reference labels",
     "Table A.6 adapted to AF; A.3.5.3"),
    ("_heart_rate", "Heart-rate RMS error report", "4.3.3.1; A.3.5.3"),
]


def write_readme(path: Path, files: list[str], pdf_sha: str, meta: dict, counts: dict, paced: list[str]):
    lines = [
        "# EC57 algorithm test-report package (device v3)",
        "",
        "Generated by `scripts/ec57_submission_report.py` from the frozen evaluation results. **Do not edit any file "
        "in this folder by hand**; regenerate instead.",
        "",
        f"Document {meta['doc_id']}, revision {meta['revision']}, {meta['date']}.",
        "",
        "## Regenerate",
        "",
        "```",
        "cd <repository root>",
        "PYTHONPATH=src:scripts .venv/bin/python scripts/ec57_submission_report.py "
        "[--doc-id ID] [--revision REV] [--date YYYY-MM-DD]",
        ".venv/bin/python -m pytest tests/test_ec57_submission.py",
        "```",
        "",
        "Inputs (read only): `results/ec57/ec57_results_v3.json`, `results/ec57/model_v3.json`, "
        "`results/ec57/model_v2.json` and `results/ec57/model.json` (superseded v2, v1), "
        "`results/beatclass_v3/model.json`, `results/ec57/device_correlation.json`, "
        "`results/ec57/wfdb_crosscheck.json`, the device annotation files in `results/ec57/annotations_v3/` and "
        "the reference annotations in "
        "`data/mitdb`, `data/nstdb` (used only to list AF episode start / stop times; the script checks that they "
        "reproduce the frozen per-record AF results exactly). All statistics are computed with the helpers of "
        "`src/afib_detect/ec57.py`, and the script stops if any recomputed aggregate differs from the frozen "
        "summary.",
        "",
        "## Note on formats",
        "",
        "FDA does not prescribe these file formats. The layouts follow the example reports of ANSI/AAMI EC57 "
        "Annex A (the formats printed by the WFDB tools bxb, rxr and epicmp). In an FDA submission (for example "
        "the performance-testing section of an eSTAR) the PDF report is attached; the .txt / .csv files are the "
        "machine-readable supporting data. The results were computed by a Python implementation of bxb / rxr / "
        "epicmp and cross-checked against the reference WFDB programs on the same annotation files "
        "(`docs/regulatory/WFDB_CROSSCHECK.md`; section 5 of the PDF).",
        "",
        "The superseded v2 package is in git history (commit 7658de1).",
        "",
        "## Files",
        "",
        "| File | Content | EC57 reference |",
        "|---|---|---|",
        f"| `{PDF_NAME}` | The test report (sections 1-9, appendices A-B) | Clause 3.5, Annex A.3.5 |",
        "| `summary_key_statistics.txt/.csv`, `summary_key_statistics_heart_rate.csv` | Key gross / average "
        "statistics with bootstrap 95 % limits | A.3.5.1 |",
    ]
    for pre, lab in (("mitdb", f"MIT-BIH, {counts['MIT-BIH']} records"), ("nstdb", f"NST, {counts['NST']} records")):
        for sfx, d, ref in FILE_DOCS:
            lines.append(f"| `{pre}{sfx}.txt/.csv` | {lab}: {d} | {ref} |")
    for sfx, d, ref in FILE_DOCS:
        if any(f.startswith(f"{PACED_PREFIX}{sfx}.") for f in files):
            lines.append(f"| `{PACED_PREFIX}{sfx}.txt/.csv` | Paced records {', '.join(paced)} (per record, no "
                         f"aggregates, 3.1.2): {d} | {ref} |")
    lines += [
        "| `MANIFEST.sha256` | SHA-256 of every file in this folder except itself (`shasum -a 256 -c MANIFEST.sha256`) "
        "| |",
        "",
        "Each .txt file is fixed-width and starts with header lines naming the device, the database, the record "
        "count, the EC57 table it corresponds to, the comparison software and the source file, followed by column "
        "definitions. In the CSV files rates are percentages with 4 decimals, durations are in seconds, `-` "
        "means undefined (zero denominator) and an empty cell means not applicable.",
        "",
        f"SHA-256 of `{PDF_NAME}`: `{pdf_sha}`",
        "",
        "## Files generated",
        "",
    ]
    lines += [f"* `{f}`" for f in sorted(files)]
    path.write_text("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--doc-id", default="EC57-ATR-AFD-V3")
    ap.add_argument("--revision", default="Draft A")
    ap.add_argument("--date", default=dt.date.today().isoformat())
    args = ap.parse_args(argv)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    res = json.loads(RES.read_text())
    m3 = json.loads(MODEL.read_text())
    m2 = json.loads(MODEL_V2.read_text())
    m1 = json.loads(MODEL_V1.read_text())
    bc = json.loads(BEATCLASS.read_text())
    dc = json.loads(DEVCORR.read_text())
    if res["model"] != m3["name"]:
        raise SystemExit("results file and model_v3.json name different models")
    if res["operating_point"] != m3["operating_point"]:
        raise SystemExit("operating point in results differs from model_v3.json")
    xj = json.loads(XCHECK.read_text())
    if xj.get("version") != DEVICE or xj.get("status") == "not_run":
        raise SystemExit(f"{XCHECK.relative_to(ROOT)} is not a completed cross-check of device {DEVICE}; run "
                         f"scripts/wfdb_crosscheck.py --version {DEVICE}")
    if xj["python_results"] != RES.relative_to(ROOT).as_posix():
        raise SystemExit("cross-check was run against a different results file")
    xcheck = dict(xj["summary"], wfdb_version=xj.get("wfdb_version", "unknown"), generated=xj["generated"])
    summary = res["summary"]
    recs = res["records"]

    hash_check = {}
    checks = [("model", ROOT / m3["model_file"], m3["model_sha256"]),
              ("beatdet", BEATDET_SRC, m3["beatdet_sha256"]),
              ("bc_spec", ROOT / m3["beatclass_spec"], m3["beatclass_spec_sha256"])]
    checks += [(f"bc_{c}", ROOT / mm["file"], mm["sha256"]) for c, mm in m3["beatclass_models"].items()]
    for k, p, h in checks:
        hash_check[k] = ("verified: file matches" if p.exists() and sha256(p) == h else
                         "NOT VERIFIED: file missing or different")
    if bc["models"] != m3["beatclass_models"]:
        raise SystemExit("beat classifier models differ between model_v3.json and beatclass_v3/model.json")

    by_db = {}
    for sk, db, prefix, long in DBS:
        rows = [r for r in recs if r["db"] == db and not r["paced"]]
        if len(rows) != summary[sk]["n_records"]:
            raise SystemExit(f"{sk}: {len(rows)} records but summary says {summary[sk]['n_records']}")
        by_db[sk] = rows
    paced_rows = [r for r in recs if r["paced"]]

    meta = dict(
        device=f"{m3['name']} (v{m3['version']}); AF model SHA-256 {m3['model_sha256']}; beat detector "
               f"firmware/beatdet/beatdet.c SHA-256 {m3['beatdet_sha256']}; beat classifier spec "
               f"{m3['beatclass_spec']} SHA-256 {m3['beatclass_spec_sha256'][:16]}...",
        comparison=f"src/afib_detect/ec57.py (Python implementation of the bxb / rxr / epicmp comparisons; "
                   f"cross-checked against WFDB {xcheck['wfdb_version']} bxb / rxr / epicmp: "
                   f"{xcheck['n_primary_mismatch']} differences in {xcheck['n_primary']} statistics)",
        source=f"results/ec57/ec57_results_v3.json (SHA-256 {sha256(RES)})",
        doc_id=args.doc_id, revision=args.revision, date=args.date)

    # AF episode details (recomputed and checked against the frozen results)
    details = {}
    for sk, _, _, _ in DBS:
        for r in by_db[sk]:
            details[(r["db"], r["rec"])] = af_details(r)

    groups = []
    written = []
    af_text = {}
    for sk, db, prefix, long in DBS:
        rows = by_db[sk]
        su = summary[sk]
        lab = (f"{long} ({db})" +
               (f"; paced records {', '.join(sorted(r['rec'] for r in paced_rows))} excluded (EC57 3.1.2)"
                if db == "mitdb" else "; noise-only records bw, em, ma excluded (EC57 3.1.2)"))
        reps = [
            bxb_veb_report(rows, prefix, lab, summary=su),
            bxb_sveb_report(rows, prefix, lab, summary=su),
            matrix_report(rows, prefix, lab),
            shutdown_report(rows, prefix, lab, summary=su),
            runs_report(rows, prefix, lab, "V", summary=su),
            runs_report(rows, prefix, lab, "S", summary=su),
            af_report(rows, prefix, lab, "af", summary=su),
            af_report(rows, prefix, lab, "af_afl", summary=su),
            af_detection_report(rows, details, prefix, lab, summary=su),
            af_false_report(rows, details, prefix, lab, summary=su),
            hr_report(rows, prefix, lab, summary=su),
        ]
        groups.append((f"{long} ({len(rows)} records)", reps))
        g = su["af_gross"]
        fmt = lambda v: "-" if undefined(v) else f"{100 * v:.1f} %"
        af_text[sk] = (f"{sk}: AF gross episode Se {fmt(g['ep_se'])}, episode +P {fmt(g['ep_ppv'])}, duration Se "
                       f"{fmt(g['dur_se'])}, duration +P {fmt(g['dur_ppv'])}; false AF episodes "
                       f"{su['false_af_episodes']}; detected reference episodes {su['detection_delay_s'].get('n', 0)}"
                       + (f", time to detection median {su['detection_delay_s']['median']:.1f} s, maximum "
                          f"{su['detection_delay_s']['max']:.1f} s (retrospective analysis)."
                          if su["detection_delay_s"].get("n", 0) else "."))
    plab = (f"MIT-BIH Arrhythmia Database (mitdb), paced records {', '.join(r['rec'] for r in paced_rows)}; "
            f"reported per record, excluded from all aggregates (EC57 3.1.2)")
    preps = [bxb_veb_report(paced_rows, PACED_PREFIX, plab, aggregates=False),
             bxb_sveb_report(paced_rows, PACED_PREFIX, plab, aggregates=False),
             shutdown_report(paced_rows, PACED_PREFIX, plab, aggregates=False),
             runs_report(paced_rows, PACED_PREFIX, plab, "V", aggregates=False),
             runs_report(paced_rows, PACED_PREFIX, plab, "S", aggregates=False),
             af_report(paced_rows, PACED_PREFIX, plab, "af", aggregates=False),
             hr_report(paced_rows, PACED_PREFIX, plab, aggregates=False)]
    for rp in preps:
        rp.notes = ["PACED RECORDS: reported record by record only; excluded from every aggregate (EC57 3.1.2)."] \
                   + rp.notes
    groups.append(("Appendix A: paced records", preps))
    key_rep = key_stats_report(summary)

    for _, reps in groups:
        for rp in reps:
            written += write_report(rp, meta, out)
    written += write_report(key_rep, meta, out)

    # identification of inputs
    ann_sha, ann_n = sha256_dir(ANN, "*.ec57")
    inputs = [
        ("results/ec57/ec57_results_v3.json", "frozen v3 results", sha256(RES)),
        ("results/ec57/model_v3.json", "device identification v3", sha256(MODEL)),
        ("results/ec57/model_v2.json", "device identification v2 (superseded)", sha256(MODEL_V2)),
        ("results/ec57/model.json", "device identification v1 (superseded)", sha256(MODEL_V1)),
        ("results/beatclass_v3/model.json", "beat classifier identification", sha256(BEATCLASS)),
        ("results/ec57/device_correlation.json", "host device correlation (v1)", sha256(DEVCORR)),
        ("results/ec57/wfdb_crosscheck.json", "WFDB bxb / rxr / epicmp cross-check", sha256(XCHECK)),
        (m3["model_file"], "AF model (v3)", sha256(ROOT / m3["model_file"])),
    ] + [(mm["file"], f"beat classifier {c}", sha256(ROOT / mm["file"]))
         for c, mm in sorted(m3["beatclass_models"].items(), key=lambda x: "VSFQ".index(x[0]))] + [
        ("firmware/beatdet/beatdet.c", "beat detector source", sha256(BEATDET_SRC)),
        ("src/afib_detect/ec57.py", "comparison software", sha256(ROOT / "src/afib_detect/ec57.py")),
        ("tests/test_ec57.py", "comparison software tests", sha256(ROOT / "tests/test_ec57.py")),
        ("scripts/wfdb_crosscheck.py", "WFDB cross-check script", sha256(ROOT / "scripts/wfdb_crosscheck.py")),
        ("scripts/ec57_submission_report.py", "this report generator", sha256(Path(__file__).resolve())),
        (f"results/ec57/annotations_v3/ ({ann_n} files)", "device test annotation files (combined hash of "
                                                          "sorted path + file SHA-256)", ann_sha),
    ]
    for db in ("mitdb", "nstdb"):
        p = DATA / f"{db}.SHA256SUMS.txt"
        if p.exists():
            inputs.append((f"data/{db}.SHA256SUMS.txt", f"{db} file checksums (PhysioNet)", sha256(p)))
    outputs = [(p.name, sha256(p)) for p in sorted(written, key=lambda x: x.name)]

    tr = m3["training_subjects"] + bc["training_subjects"]
    ctx = dict(meta=meta, summary=summary, model=m3, model_v2=m2, model_v1=m1, beatclass=bc, devcorr=dc,
               xcheck=xcheck,
               hash_check=hash_check, git=git_info(), key_report=key_rep, af_text=af_text,
               paced_recs=[r["rec"] for r in paced_rows], nst_recs=[r["rec"] for r in by_db["NST"]],
               overlap_count=sum(1 for x in tr if x.split("/")[0] in ("mitdb", "nstdb")),
               env=dict(platform=platform.platform(), python=platform.python_version(), pkgs=pkg_versions()))
    pdf = out / PDF_NAME
    build_pdf(pdf, ctx, groups, inputs, outputs)
    pdf_sha = sha256(pdf)
    files = [p.name for p in written] + [PDF_NAME, "README.md", "MANIFEST.sha256"]
    write_readme(out / "README.md", files, pdf_sha, meta, {sk: summary[sk]["n_records"] for sk, _, _, _ in DBS},
                 [r["rec"] for r in paced_rows])
    man = sorted(p.name for p in out.iterdir() if p.is_file() and p.name != "MANIFEST.sha256")
    (out / "MANIFEST.sha256").write_text("".join(f"{sha256(out / n)}  {n}\n" for n in man))
    stale = set(man) - set(files)
    if stale:
        print(f"warning: files in {out} not produced by this run: {sorted(stale)}", file=sys.stderr)
    print(f"wrote {len(files)} files to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
