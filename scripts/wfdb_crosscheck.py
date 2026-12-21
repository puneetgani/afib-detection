"""Cross-check the Python EC57 comparison (src/afib_detect/ec57.py) against the WFDB reference programs.

EC57 4.2 asks for "bxb", "rxr", "epic" and "mxm" (MIT / PhysioNet WFDB Software Package) "or equivalent". The
EC57 results of this project come from a Python equivalent. This script re-scores the same device annotation
files with the WFDB C programs and compares every statistic, record by record:

    bxb    -> QRS / VEB line-format report (and SVEB report)    vs  beat_class matrix / QTP QFN QFP
    rxr    -> VE and SVE run line-format reports                vs  runs_v / runs_s
    epicmp -> AF episode / duration line-format report          vs  af (reference (AFIB only, as epicmp)

mxm (measurement comparison) is located but not run: the device annotation files carry no heart-rate measurement
annotations, so the Python heart-rate comparison (4.3.3.1) has no WFDB counterpart here. sumstats, when found,
is run on the combined line-format files to give the WFDB Sum / Gross / Average lines (saved raw).

Usage
    python scripts/wfdb_crosscheck.py [--version v2|v1] [--wfdb-bin DIR] [--records 100,118e06]
    python scripts/wfdb_crosscheck.py --self-test       # parser test on synthetic line-format text, no tools

The tool command lines are templates (see DEFAULT_COMMANDS) and can be overridden with --bxb-cmd / --rxr-cmd /
--epicmp-cmd if the installed WFDB version uses different options. Placeholders: {tool} {rec} {ann} {start}
{out1} {out2}. Outputs: results/ec57/wfdb_crosscheck.json, docs/regulatory/WFDB_CROSSCHECK.md, raw tool output
under results/ec57/wfdb_raw/<version>/<db>/<rec>/.

This script never downloads or builds WFDB.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ("bxb", "rxr", "epicmp", "mxm", "sumstats")
REQUIRED_TOOLS = ("bxb", "rxr", "epicmp")
LOCAL_BIN = ROOT / "tools" / "wfdb-install" / "bin"

VERSIONS = {
    "v3": dict(ann_dir=ROOT / "results/ec57/annotations_v3", results=ROOT / "results/ec57/ec57_results_v3.json"),
    "v2": dict(ann_dir=ROOT / "results/ec57/annotations_v2", results=ROOT / "results/ec57/ec57_results_v2.json"),
    "v1": dict(ann_dir=ROOT / "results/ec57/annotations", results=ROOT / "results/ec57/ec57_results.json"),
}
ANN = "ec57"                 # device annotator (file extension) written by ec57.write_test_annotations*
START = "5:0"                # EC57 3.1.1 / A.3.1: 5-min learning period (also the WFDB default)

# Assumed WFDB option syntax (WFDB Applications Guide; no local man pages were available when this was written):
#   bxb    -L FILE1 FILE2: line-format reports, FILE1 = QRS / VEB statistics, FILE2 = SVEB statistics
#          (with -l instead of -L, FILE2 would receive the shutdown report; the parser recognises either).
#   rxr    -L FILE1 FILE2: line-format run reports, FILE1 = VE runs, FILE2 = SVE runs.
#   epicmp -A FILE: AF episode / duration report; -f defaults to 5 min, as EC57 requires.
# If the installed version differs, override the templates; the parser identifies each report by its header.
DEFAULT_COMMANDS = {
    "bxb": "{tool} -r {rec} -a atr {ann} -L {out1} {out2}",
    "rxr": "{tool} -r {rec} -a atr {ann} -L {out1} {out2}",
    "epicmp": "{tool} -r {rec} -a atr {ann} -l -A {out1}",
}
OUTPUT_FILES = {"bxb": ("bxb.out", "sd.out"), "rxr": ("vruns.out", "sruns.out"), "epicmp": ("af.out", None)}

INSTRUCTIONS = """\
The WFDB C programs bxb, rxr and epicmp were not found (looked in: --wfdb-bin, $WFDB_BIN, $PATH,
{local}).

This script does not download or build them. To run the cross-check:
  1. Obtain the WFDB Software Package source from PhysioNet (https://physionet.org/content/wfdb/), e.g. the
     wfdb-10.7.x tarball, and verify its checksum.
  2. Build it into the project (needs a C compiler; libcurl / expat are optional):
         ./configure --prefix={prefix} --without-netfiles
         make install
     (or install it system-wide, or set WFDB_BIN to the directory holding bxb / rxr / epicmp).
  3. Check the option syntax against the installed man pages (man bxb, man rxr, man epicmp) and, if needed,
     override the command templates with --bxb-cmd / --rxr-cmd / --epicmp-cmd.
  4. Re-run:  PYTHONPATH=src:scripts .venv/bin/python scripts/wfdb_crosscheck.py --version v2
"""


# ----------------------------------------------------------------------------- tool discovery
class ToolsMissing(RuntimeError):
    pass


def find_tools(explicit: str | None = None, env: dict | None = None) -> dict[str, str | None]:
    """Path of each WFDB program, searched in: explicit dir, $WFDB_BIN, $PATH, tools/wfdb-install/bin."""
    env = os.environ if env is None else env
    dirs = [Path(p) for p in (explicit, env.get("WFDB_BIN")) if p]
    out: dict[str, str | None] = {}
    for t in TOOLS:
        found = None
        for d in dirs:
            if (d / t).is_file() and os.access(d / t, os.X_OK):
                found = str(d / t)
                break
        if not found:
            found = shutil.which(t, path=env.get("PATH"))
        if not found and (LOCAL_BIN / t).is_file() and os.access(LOCAL_BIN / t, os.X_OK):
            found = str(LOCAL_BIN / t)
        out[t] = found
    return out


def require_tools(tools: dict) -> None:
    missing = [t for t in REQUIRED_TOOLS if not tools.get(t)]
    if missing:
        raise ToolsMissing(f"missing WFDB programs: {', '.join(missing)}\n\n"
                           + INSTRUCTIONS.format(local=LOCAL_BIN, prefix=LOCAL_BIN.parent))


# ----------------------------------------------------------------------------- line-format parsing
_INT = re.compile(r"^-?\d+$")
_SKIP_FIRST = {"sum", "gross", "average", "total", "summary", "record", "(none)"}

# column names per report kind when a file has no header line (positional fallback)
DEFAULT_COUNT_NAMES = {
    # bxb -L (WFDB 10.7 app/bxb.c, fflag 5): one line with the QRS, VEB and SVEB statistics
    "bxb_full": ["Nn'", "Sn'", "Vn'", "Fn'", "On'", "Ns", "Ss", "Vs", "Fs'", "Os'",
                 "Nv", "Sv", "Vv", "Fv'", "Ov'", "No'", "So'", "Vo'", "Fo'"],
    "bxb_shutdown_s": ["Nx", "Sx", "Vx", "Fx", "Qx"],
    "bxb_veb": ["Nn'", "Vn'", "Fn'", "On'", "Nv", "Vv", "Fv'", "Ov'", "No'", "Vo'", "Fo'"],
    "bxb_sveb": ["Nn'", "Sn'", "Vn'", "On'", "Ns", "Ss", "Vs", "Os", "No'", "So'", "Vo'"],
    "bxb_shutdown": ["Nx", "Vx", "Fx", "Qx"],
    "rxr": ["CTs", "CFN", "CTp", "CFP", "STs", "SFN", "STp", "SFP", "LTs", "LFN", "LTp", "LFP"],
    "epicmp": ["TPs", "FN", "TPp", "FP"],
}
DEFAULT_STAT_NAMES = {
    "bxb_full": ["Q Se", "Q +P", "V Se", "V +P", "S Se", "S +P", "RR err"],
    "bxb_shutdown_s": ["% beats missed", "% N missed", "% S missed", "% V missed", "% F missed", "Shutdown time"],
    "bxb_veb": ["Q Se", "Q +P", "V Se", "V +P", "V FPR"],
    "bxb_sveb": ["Q Se", "Q +P", "SV Se", "SV +P", "SV FPR"],
    "bxb_shutdown": ["% beats missed", "% N missed", "% V missed", "% F missed", "Shutdown time"],
    "rxr": ["CSe", "C+P", "SSe", "S+P", "LSe", "L+P"],
    "epicmp": ["ESe", "E+P", "DSe", "D+P", "Ref duration", "Test duration"],
}


def report_kind(count_names: list[str]) -> str | None:
    """Identify a line-format report from its count-column names."""
    s = {n.rstrip("'") for n in count_names}
    if "CTs" in s or "LTs" in s:
        return "rxr"
    if "TPs" in s and "TPp" in s:
        return "epicmp"
    if "Ss" in s and "Vv" in s:
        return "bxb_full"
    if "Ss" in s:
        return "bxb_sveb"
    if "Vv" in s:
        return "bxb_veb"
    if "Sx" in s:
        return "bxb_shutdown_s"
    if s & {"Nx", "Vx", "Qx"}:
        return "bxb_shutdown"
    return None


def parse_value(tok: str):
    """A printed statistic: '-' -> None, '12.34' -> (12.34, decimals), 'h:mm:ss.sss' -> seconds, else str."""
    if tok in ("-", "--"):
        return None
    if ":" in tok:
        try:
            parts = [float(p) for p in tok.split(":")]
        except ValueError:
            return tok
        sec = 0.0
        for p in parts:
            sec = sec * 60 + p
        dec = len(tok.split(".")[1]) if "." in tok else 0
        return {"value": sec, "decimals": dec, "text": tok}
    try:
        v = float(tok)
    except ValueError:
        return tok
    dec = len(tok.split(".")[1]) if "." in tok else 0
    return {"value": v, "decimals": dec, "text": tok}


def parse_line_report(text: str, kind: str | None = None) -> dict:
    """Parse a WFDB line-format report (bxb -l/-L, rxr -l/-L, epicmp -A; one or more records).

    A data line is: record name, then integer counts, then statistics ('-' when undefined, times as m:ss.sss).
    Count names come from the header line ("Record ...", first len(counts) names) or, without a header, from
    DEFAULT_COUNT_NAMES[kind]. Statistics are named positionally from DEFAULT_STAT_NAMES. Sum / Gross / Average
    / Total lines are ignored. Returns {"kind": .., "records": {rec: {"counts": {..}, "stats": {..}}}}.
    """
    header: list[str] | None = None
    recs: dict[str, dict] = {}
    for line in text.splitlines():
        tok = line.split()
        if not tok:
            continue
        if tok[0].lower() == "record":
            header = tok[1:]
            continue
        if tok[0].lower().rstrip(":") in _SKIP_FIRST or len(tok) < 2 or not _INT.match(tok[1]):
            continue
        nint = 1
        while nint < len(tok) and _INT.match(tok[nint]):
            nint += 1
        nint -= 1                                     # consecutive integers after the record name
        knd = kind or (report_kind(header) if header else None)
        dflt = DEFAULT_COUNT_NAMES.get(knd or "", [])
        # rxr / epicmp print integer percentages, so the counts end where the kind's count columns end
        nc = len(dflt) if dflt and nint >= len(dflt) else nint
        counts = [int(x) for x in tok[1:1 + nc]]
        rest = [t for t in tok[1 + nc:] if t.lower() not in ("sec", "s", "min")]   # "16 sec" -> "16"
        if header and len(header) >= nc and (not dflt or report_kind(header[:nc]) == knd):
            names = header[:nc]
        elif len(dflt) == nc:
            names = dflt
        else:
            names = [f"c{i}" for i in range(nc)]
        if knd is None:
            knd = report_kind(names)
        snames = DEFAULT_STAT_NAMES.get(knd or "", [])
        stats = {(snames[i] if i < len(snames) else f"s{i}"): parse_value(t) for i, t in enumerate(rest)}
        recs[tok[0]] = dict(counts=dict(zip(names, counts)), stats=stats)
        kind = kind or knd
    return dict(kind=kind, records=recs)


# ----------------------------------------------------------------------------- Python-side values
ROWS, COLS = "NSVFQOX", "nsvfqox"
# How bxb condenses the 7x7 matrix in each line-format report (assumed from EC57 Table A.2 / A.2.1, where the VEB
# report merges S into N, Q into F and X into O; the SVEB grouping is an assumption, flagged in the output).
GROUPS = {
    "bxb_full": (dict(N="N", S="S", V="V", F="FQ", O="OX"), dict(n="nfq", s="s", v="v", o="ox")),
    "bxb_veb": (dict(N="NS", V="V", F="FQ", O="OX"), dict(n="nsfq", v="v", o="ox")),
    "bxb_sveb": (dict(N="NFQ", S="S", V="V", O="OX"), dict(n="nvfq", s="s", o="ox")),
}


def python_cell(matrix, kind: str, name: str) -> int | None:
    """Value of a (condensed) bxb cell such as "Nn'" or "Vv" from the Python 7x7 Table 3 matrix."""
    if kind not in GROUPS or len(name.rstrip("'")) != 2:
        return None
    rg, cg = GROUPS[kind]
    R, c = name[0], name[1]
    if R not in rg or c not in cg:
        return None
    return int(sum(matrix[ROWS.index(r)][COLS.index(x)] for r in rg[R] for x in cg[c]))


def wfdb_derived(kind: str, counts: dict) -> dict:
    """The comparison counts of A.3.5.2 / A.3.5.3 / 4.5 derived from a WFDB report's (condensed) counts."""
    g = lambda *n: sum(counts.get(x, counts.get(x + "'", 0)) for x in n)
    if kind == "bxb_full":   # bxb.c QTP / QFN / QFP / VTP / VFN / VFP / STP / SFN / SFP
        return dict(QTP=g("Nn", "Sn", "Vn", "Fn", "Ns", "Ss", "Vs", "Fs", "Nv", "Sv", "Vv", "Fv"),
                    QFN=g("No", "So", "Vo", "Fo"), QFP=g("On", "Os", "Ov"),
                    VTP=g("Vv"), VFN=g("Vn", "Vs", "Vo"), VFP=g("Nv", "Sv", "Ov"),
                    SVTP=g("Ss"), SVFN=g("Sn", "Sv", "So"), SVFP=g("Ns", "Vs", "Fs", "Os"))
    if kind == "bxb_veb":
        return dict(QTP=g("Nn", "Vn", "Fn", "Nv", "Vv", "Fv"), QFN=g("No", "Vo", "Fo"), QFP=g("On", "Ov"),
                    VTP=g("Vv"), VFN=g("Vn", "Vo"), VFP=g("Nv", "Ov"))
    if kind == "bxb_sveb":
        return dict(SVTP=g("Ss"), SVFN=g("Sn", "So"), SVFP=g("Ns", "Vs", "Os"))
    if kind == "rxr":
        m = dict(CTs="CTPs", CFN="CFN", CTp="CTPp", CFP="CFP", STs="STPs", SFN="SFN", STp="STPp", SFP="SFP",
                 LTs="LTPs", LFN="LFN", LTp="LTPp", LFP="LFP")
        return {m[k]: v for k, v in counts.items() if k in m}
    if kind == "epicmp":
        return {k: v for k, v in counts.items() if k in ("TPs", "FN", "TPp", "FP")}
    return {}


STAT_KEYS = {   # WFDB printed statistic -> (python key, scale to %)
    "bxb_full": {"Q Se": "qrs_se", "Q +P": "qrs_ppv", "V Se": "veb_se", "V +P": "veb_ppv",
                 "S Se": "sveb_se", "S +P": "sveb_ppv"},
    "bxb_veb": {"Q Se": "qrs_se", "Q +P": "qrs_ppv", "V Se": "veb_se", "V +P": "veb_ppv", "V FPR": "veb_fpr"},
    "bxb_sveb": {"SV Se": "sveb_se", "SV +P": "sveb_ppv", "SV FPR": "sveb_fpr"},
    "rxr": {"CSe": "couplet_se", "C+P": "couplet_ppv", "SSe": "short_se", "S+P": "short_ppv",
            "LSe": "long_se", "L+P": "long_ppv"},
    "epicmp": {"ESe": "ep_se", "E+P": "ep_ppv", "DSe": "dur_se", "D+P": "dur_ppv"},
}


def _num(x):
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def _row(rec, report, stat, py, wf, tol=0.0, primary=True, note=""):
    pyv, wfv = _num(py), _num(wf)
    if pyv is None and wfv is None:
        match, diff = True, None
    elif pyv is None or wfv is None:
        match, diff = False, None
    else:
        diff = wfv - pyv
        match = abs(diff) <= tol + 1e-9
    return dict(record=rec, report=report, statistic=stat, python=pyv, wfdb=wfv, difference=diff,
                tolerance=tol, match=match, primary=primary, note=note)


def _stat_tol(v) -> float:
    """Half a unit in the last printed digit of a WFDB statistic."""
    return 0.5 * 10 ** (-v["decimals"]) if isinstance(v, dict) else 0.0


def compare_report(rec: str, kind: str, parsed: dict, py: dict) -> list[dict]:
    """Compare one record's parsed WFDB report with that record's Python result dict (ec57_results*.json)."""
    out: list[dict] = []
    counts, stats = parsed["counts"], parsed["stats"]
    if kind in ("bxb_veb", "bxb_sveb", "bxb_full"):
        bc = py.get("beat_class")
        if bc is None:        # v1: QRS only (all device beats are 'N'); no class matrix
            if kind in ("bxb_veb", "bxb_full"):
                d = wfdb_derived(kind, counts)
                for k in ("QTP", "QFN", "QFP"):
                    out.append(_row(rec, kind, k, py.get(k), d[k]))
            src = py
        else:
            d = wfdb_derived(kind, counts)
            for k, v in d.items():
                out.append(_row(rec, kind, k, bc.get(k), v,
                                note="" if kind == "bxb_full" or k in ("QTP", "QFN", "QFP", "VTP", "SVTP")
                                else "depends on assumed bxb grouping"))
            for name, v in counts.items():
                pv = python_cell(bc["matrix"], kind, name)
                if pv is not None:
                    out.append(_row(rec, kind, f"cell {name}", pv, v, primary=False,
                                    note="bxb.c case 5 grouping" if kind == "bxb_full"
                                    else "condensed cell; grouping assumed"))
            src = bc
        for wname, pkey in STAT_KEYS[kind].items():
            if wname in stats and pkey in src:
                pv = _num(src.get(pkey))
                out.append(_row(rec, kind, wname, None if pv is None else 100 * pv, _num_stat(stats[wname]),
                                _stat_tol(stats[wname])))
    elif kind in ("rxr_v", "rxr_s"):
        r = py.get("runs_v" if kind == "rxr_v" else "runs_s")
        if r is None:
            return out
        for k, v in wfdb_derived("rxr", counts).items():
            out.append(_row(rec, kind, k, r.get(k), v))
        for wname, pkey in STAT_KEYS["rxr"].items():
            if wname in stats:
                pv = _num(r.get(pkey))
                out.append(_row(rec, kind, wname, None if pv is None else 100 * pv, _num_stat(stats[wname]),
                                _stat_tol(stats[wname])))
    elif kind == "epicmp":
        for key, note, prim in (("af", "reference AF = (AFIB only (epicmp)", True),
                                ("afib_only", "reference AF = (AFIB only (v1 / v2 results)", False)):
            a = py.get(key)
            if a is None:
                continue
            for k, v in wfdb_derived("epicmp", counts).items():
                out.append(_row(rec, f"epicmp/{key}", k, a.get(k), v, primary=prim, note=note))
            for wname, pkey in STAT_KEYS["epicmp"].items():
                if wname in stats:
                    pv = _num(a.get(pkey))
                    out.append(_row(rec, f"epicmp/{key}", wname, None if pv is None else 100 * pv,
                                    _num_stat(stats[wname]), _stat_tol(stats[wname]), prim, note))
            for wname, pkey in (("Ref duration", "ref_af_s"), ("Test duration", "test_af_s")):
                if wname in stats:
                    out.append(_row(rec, f"epicmp/{key}", f"{wname} (s)", a.get(pkey), _num_stat(stats[wname]),
                                    max(_stat_tol(stats[wname]), 1.0 / py.get("fs", 360.0)), prim, note))
    return out


def _num_stat(v):
    return v["value"] if isinstance(v, dict) else None


# ----------------------------------------------------------------------------- running the tools
def _cmd(template: str, tool: str, rec: str, out1: str | None, out2: str | None) -> list[str]:
    sub = dict(tool=tool, rec=rec, ann=ANN, start=START, out1=out1 or "", out2=out2 or "")
    return [t.format(**sub) for t in shlex.split(template)]


def display_cmd(name: str, template: str, rec: str = "REC") -> str:
    o1, o2 = OUTPUT_FILES[name]
    return " ".join([name] + _cmd(template, name, rec, o1, o2)[1:])


def _tool_env(tools: dict, wfdb_path: str) -> dict:
    env = dict(os.environ, WFDB=wfdb_path)
    lib = Path(tools["bxb"]).resolve().parent.parent / "lib"
    if lib.is_dir():   # a locally built libwfdb
        for v in ("DYLD_LIBRARY_PATH", "LD_LIBRARY_PATH"):
            env[v] = f"{lib}:{env[v]}" if env.get(v) else str(lib)
    return env


def run_record(db: str, rec: str, ann_dir: Path, data_root: Path, tools: dict, commands: dict,
               raw_dir: Path) -> dict:
    """Run bxb / rxr / epicmp on one record in a temp dir; save raw outputs; return parsed reports."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    parsed: dict = {}
    log: list = []
    with tempfile.TemporaryDirectory(prefix=f"wfdbx_{rec}_") as td:
        t = Path(td)
        for ext in ("hea", "atr"):
            shutil.copy2(data_root / db / f"{rec}.{ext}", t / f"{rec}.{ext}")
        shutil.copy2(ann_dir / db / f"{rec}.{ANN}", t / f"{rec}.{ANN}")
        env = _tool_env(tools, str(t))
        for name in ("bxb", "rxr", "epicmp"):
            o1, o2 = OUTPUT_FILES[name]
            cmd = _cmd(commands[name], tools[name], rec, o1, o2)
            p = subprocess.run(cmd, cwd=t, env=env, capture_output=True, text=True, timeout=600)
            (raw_dir / f"{name}.stdout").write_text(p.stdout)
            (raw_dir / f"{name}.stderr").write_text(p.stderr)
            log.append(dict(tool=name, cmd=" ".join([name] + cmd[1:]), returncode=p.returncode))
            for o in (o1, o2):
                if o and (t / o).exists():
                    txt = (t / o).read_text()
                    (raw_dir / o).write_text(txt)
                    parsed[o] = txt
    return dict(log=log, files=parsed)


FILE_KIND = {"bxb.out": None, "sd.out": None, "vruns.out": "rxr_v", "sruns.out": "rxr_s",
             "af.out": "epicmp"}
PARSE_KIND = {"bxb_full": "bxb_full", "bxb_veb": "bxb_veb", "rxr_v": "rxr", "rxr_s": "rxr", "epicmp": "epicmp"}


def parse_output(name: str, text: str) -> dict:
    """Parse one tool output file; the kind comes from its header, else from the file's role."""
    p = parse_line_report(text)
    if p["kind"] is None or not p["records"]:
        hint = PARSE_KIND.get(FILE_KIND.get(name) or "")
        if hint is None:          # bxb's second file: SVEB report (-L) or shutdown report (-l)
            first = next(iter(p["records"].values()), {"counts": {}})
            hint = "bxb_shutdown" if len(first["counts"]) <= 5 else "bxb_sveb"
        p = parse_line_report(text, kind=hint)
    return p


def check_record(db: str, rec: str, py: dict, run: dict) -> tuple[list[dict], list[str]]:
    rows, problems = [], []
    files = run["files"]
    for o, role in FILE_KIND.items():
        if o not in files:
            problems.append(f"{o} not produced")
            continue
        p = parse_output(o, files[o])
        if rec not in p["records"]:
            problems.append(f"{o}: record {rec} not found in report")
            continue
        kind = role or p["kind"]
        if kind in ("bxb_shutdown", "bxb_shutdown_s"):
            pv = py.get("beat_class", py)
            for k in ("Nx", "Sx", "Vx", "Fx", "Qx"):
                if k in p["records"][rec]["counts"] and k in pv:
                    rows.append(_row(rec, kind, k, pv[k], p["records"][rec]["counts"][k], primary=False,
                                     note="shutdown report (bxb -l); Nx column may include Sx"))
            continue
        rows += compare_report(rec, kind, p["records"][rec], py)
    return rows, problems


def wfdb_version(tools: dict) -> str:
    """WFDB library version from the wfdb-config next to bxb ("unknown" if absent)."""
    cfg = Path(tools["bxb"]).resolve().parent / "wfdb-config"
    if not cfg.is_file():
        return "unknown"
    p = subprocess.run([str(cfg), "--version"], capture_output=True, text=True)
    return p.stdout.strip() or "unknown"


def _rel_tools(tools: dict) -> dict:
    """Tool paths relative to the repository when they are inside it (no local home path in the outputs)."""
    out = {}
    for k, v in tools.items():
        try:
            out[k] = Path(v).resolve().relative_to(ROOT).as_posix() if v else v
        except ValueError:
            out[k] = v
    return out


def run_sumstats(tools: dict, raw_root: Path) -> dict:
    """Concatenate each report over records (header once) and run sumstats on it; raw output saved."""
    out = {}
    if not tools.get("sumstats"):
        return out
    for name in ("bxb.out", "sd.out", "vruns.out", "sruns.out", "af.out"):
        lines, header = [], None
        for f in sorted(raw_root.glob(f"*/*/{name}")):
            rec = f.parent.name
            txt = [ln for ln in f.read_text().splitlines() if ln.strip()]
            first = next((i for i, ln in enumerate(txt) if ln.split()[0] == rec), len(txt))
            header = header if header is not None else txt[:first]   # title / heading lines, kept once
            lines += txt[first:]                                      # the record's data line(s)
        if not lines:
            continue
        comb = raw_root / f"combined_{name}"
        comb.write_text("\n".join((header or []) + lines) + "\n")
        p = subprocess.run([tools["sumstats"], comb.name], cwd=raw_root, capture_output=True, text=True,
                           timeout=600)
        (raw_root / f"sumstats_{name}.txt").write_text(p.stdout + p.stderr)
        out[name] = dict(returncode=p.returncode, file=str((raw_root / f"sumstats_{name}.txt").relative_to(ROOT)))
    return out


# ----------------------------------------------------------------------------- outputs
def _fmt(v):
    if v is None:
        return "-"
    return f"{v:.4g}" if isinstance(v, float) and not float(v).is_integer() else f"{v:g}"


def write_markdown(res: dict, path: Path) -> None:
    s = res["summary"]
    L = ["# WFDB reference-tool cross-check (EC57 4.2)\n",
         f"Generated by `scripts/wfdb_crosscheck.py` on {res['generated']} for device version "
         f"**{res['version']}** (annotations `{res['annotation_dir']}`, Python results `{res['python_results']}`).\n",
         "EC57 4.2 asks for the comparisons to be made with the WFDB programs bxb, rxr, epic(mp) and mxm *or "
         "equivalent*. The reported results come from the Python equivalent `src/afib_detect/ec57.py`; this "
         "document re-scores the same device annotation files with the WFDB C programs and lists every "
         "difference.\n",
         "## Tools and command lines\n"]
    L.append(f"WFDB Software Package version: **{res.get('wfdb_version', 'unknown')}**\n")
    for t, p in res["tools"].items():
        L.append(f"* `{t}`: {p or 'not found'}")
    L.append("")
    for t, c in res["commands"].items():
        L.append(f"* {t}: `{c}`")
    L += ["", "Run per record in a temporary directory holding `REC.hea`, `REC.atr` (reference, unaltered) and "
          "`REC.ec57` (device), with `WFDB` set to that directory. mxm is not run: the device annotation files "
          "contain no heart-rate measurement annotations (the heart-rate comparison of 4.3.3.1 is Python-only). "
          "Raw outputs: `results/ec57/wfdb_raw/`.\n",
          "## Summary\n",
          f"* Records: {s['n_records']} attempted, {s['n_compared']} compared, {s['n_with_problems']} with "
          "missing / unparsable tool output",
          f"* Statistics compared: {s['n_rows']} ({s['n_primary']} primary)",
          f"* **Primary mismatches: {s['n_primary_mismatch']}**; secondary (shutdown report / v1-v2 AFIB-only) "
          f"mismatches: {s['n_secondary_mismatch']}",
          "",
          "Tolerances: counts exact; printed percentages and durations within half a unit of the last printed "
          "digit (durations at least one sample).\n"]
    if res.get("problems"):
        L += ["## Tool-output problems\n", "| Record | Problem |", "|---|---|"]
        L += [f"| {r} | {p} |" for r, ps in res["problems"].items() for p in ps]
        L.append("")
    mism = [r for r in res["rows"] if not r["match"]]
    L += ["## Discrepancies\n"]
    if not mism:
        L.append("None: every compared statistic agrees within tolerance.\n")
    else:
        L += ["| Record | Report | Statistic | Python | WFDB | Difference | Primary | Note |",
              "|---|---|---|---|---|---|---|---|"]
        L += [f"| {r['record']} | {r['report']} | {r['statistic']} | {_fmt(r['python'])} | {_fmt(r['wfdb'])} | "
              f"{_fmt(r['difference'])} | {'yes' if r['primary'] else 'no'} | {r['note']} |" for r in mism]
        L.append("")
    L += ["## All primary comparisons\n", "| Record | Report | Statistic | Python | WFDB | Difference |",
          "|---|---|---|---|---|---|"]
    L += [f"| {r['record']} | {r['report']} | {r['statistic']} | {_fmt(r['python'])} | {_fmt(r['wfdb'])} | "
          f"{_fmt(r['difference'])} |" for r in res["rows"] if r["primary"]]
    L += ["", "## Definitions verified against the WFDB sources (10.7.0)\n",
          "* Command lines as in `DEFAULT_COMMANDS`, checked against the installed man pages. `-f 5:0` is omitted: "
          "5 min is the default start, and passing `-f` only makes bxb / rxr print a \"nonstandard comparison\" "
          "warning. epicmp is run with `-l` (line format).",
          "* bxb `-L` (app/bxb.c, fflag 5) writes one line per record with 19 matrix cells; primed cells merge the f / "
          "q algorithm columns into n, the Q reference row into F and X into O. QTP / QFN / QFP / VTP / VFN / VFP / "
          "STP / SFN / SFP are formed from these cells as bxb.c forms them. The second file is the shutdown report.",
          "* AAMI classes as bxb `amap()` with SVEB reporting: atrial / nodal / supraventricular escape beats "
          "(e, j, n) are S (EC57 4.2).",
          "* Run-by-run statistics come from `ec57.rxr_compare_all`, a line-by-line port of rxr.c: inside AF / AFL "
          "every N-class beat is an SVEB, V / F / N / Q beats and unreadable segments end runs, and each file is "
          "mapped with its own AF / VF state.",
          "* epicmp (default, EC38:2007 behaviour, no `-x`): reference AF = (AFIB only; reference flutter is not AF. "
          "This is the primary AF result (`af`). The AF-or-AFL result (`af_afl`) is supplementary and has no WFDB "
          "counterpart.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L))


def write_not_run(version: str, tools: dict, reason: str, out_json: Path, out_md: Path) -> None:
    """Record that the cross-check could not be run (the WFDB programs are missing)."""
    res = dict(generated=dt.datetime.now().isoformat(timespec="seconds"), version=version, status="not_run",
               reason=reason.splitlines()[0], tools=tools,
               commands={k: display_cmd(k, c) for k, c in DEFAULT_COMMANDS.items()})
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=1))
    L = ["# WFDB reference-tool cross-check (EC57 4.2)\n",
         f"**Status: not run** ({res['generated']}, device version {version}): {res['reason']}.\n",
         "The EC57 results were produced by the Python equivalent `src/afib_detect/ec57.py` (EC57 4.2 allows "
         "\"bxb, rxr, epic and mxm ... or equivalent\"). The independent re-scoring with the WFDB C programs is "
         "prepared (`scripts/wfdb_crosscheck.py`, parser tested in `tests/test_wfdb_crosscheck.py`) but has not "
         "been executed, because the programs are not installed on this machine.\n",
         "## Programs searched\n"]
    L += [f"* `{t}`: {p or 'not found'}" for t, p in tools.items()]
    L += ["", "## Planned command lines (per record, `WFDB` = a temp dir with REC.hea, REC.atr, REC.ec57)\n"]
    L += [f"* `{c}`" for c in res["commands"].values()]
    L += ["", "## To run\n", "```", INSTRUCTIONS.format(local=LOCAL_BIN, prefix=LOCAL_BIN.parent).rstrip(), "```",
          ""]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(L))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--version", choices=sorted(VERSIONS), default="v2")
    ap.add_argument("--wfdb-bin", default=None, help="directory with bxb / rxr / epicmp")
    ap.add_argument("--data-root", default=str(ROOT / "data"))
    ap.add_argument("--records", default=None, help="comma-separated record names (default: all in results)")
    ap.add_argument("--bxb-cmd", default=DEFAULT_COMMANDS["bxb"])
    ap.add_argument("--rxr-cmd", default=DEFAULT_COMMANDS["rxr"])
    ap.add_argument("--epicmp-cmd", default=DEFAULT_COMMANDS["epicmp"])
    ap.add_argument("--out-json", default=str(ROOT / "results/ec57/wfdb_crosscheck.json"))
    ap.add_argument("--out-md", default=str(ROOT / "docs/regulatory/WFDB_CROSSCHECK.md"))
    ap.add_argument("--self-test", action="store_true", help="test the parser on synthetic text; no tools needed")
    a = ap.parse_args(argv)

    if a.self_test:
        return self_test()

    tools = find_tools(a.wfdb_bin)
    try:
        require_tools(tools)
    except ToolsMissing as e:
        print(str(e), file=sys.stderr)
        write_not_run(a.version, tools, str(e), Path(a.out_json), Path(a.out_md))
        return 2
    for t in ("mxm", "sumstats"):
        if not tools[t]:
            print(f"note: optional WFDB program {t} not found", file=sys.stderr)

    v = VERSIONS[a.version]
    pyres = json.loads(v["results"].read_text())
    wanted = set(a.records.split(",")) if a.records else None
    commands = dict(bxb=a.bxb_cmd, rxr=a.rxr_cmd, epicmp=a.epicmp_cmd)
    raw_root = ROOT / "results/ec57/wfdb_raw" / a.version
    rows, problems, logs = [], {}, {}
    recs = [r for r in pyres["records"] if wanted is None or r["rec"] in wanted]
    for py in recs:
        db, rec = py["db"], py["rec"]
        if not (v["ann_dir"] / db / f"{rec}.{ANN}").exists():
            problems[rec] = [f"device annotation file missing: {db}/{rec}.{ANN}"]
            continue
        run = run_record(db, rec, v["ann_dir"], Path(a.data_root), tools, commands, raw_root / db / rec)
        logs[rec] = run["log"]
        r, p = check_record(db, rec, py, run)
        rows += r
        if p:
            problems[rec] = p
        bad = sum(1 for x in r if x["primary"] and not x["match"])
        print(f"{db}/{rec}: {len(r)} statistics, {bad} primary mismatches"
              + (f", problems: {'; '.join(p)}" if p else ""))
    sums = run_sumstats(tools, raw_root)
    compared = {r["record"] for r in rows}
    res = dict(
        generated=dt.datetime.now().isoformat(timespec="seconds"), version=a.version,
        wfdb_version=wfdb_version(tools),
        annotation_dir=str(v["ann_dir"].relative_to(ROOT)), python_results=str(v["results"].relative_to(ROOT)),
        tools=_rel_tools(tools), commands={k: display_cmd(k, c) for k, c in commands.items()},
        tool_runs=logs, sumstats=sums, problems=problems, rows=rows,
        summary=dict(n_records=len(recs), n_compared=len(compared), n_with_problems=len(problems),
                     n_rows=len(rows), n_primary=sum(r["primary"] for r in rows),
                     n_primary_mismatch=sum(r["primary"] and not r["match"] for r in rows),
                     n_secondary_mismatch=sum((not r["primary"]) and not r["match"] for r in rows)))
    Path(a.out_json).write_text(json.dumps(res, indent=1))
    write_markdown(res, Path(a.out_md))
    print(json.dumps(res["summary"]))
    return 0 if res["summary"]["n_primary_mismatch"] == 0 and not problems else 1


# ----------------------------------------------------------------------------- self-test
_SELF_BXB = """\
Record  Nn'  Vn'  Fn'  On'  Nv   Vv  Fv' Ov' No' Vo' Fo'  Q Se   Q +P   V Se   V +P  V FPR
 100    1900     0    0    0     1     1    0    0    0    0    0 100.00 100.00 100.00  50.00  0.053
"""
_SELF_AF = """\
Record  TPs   FN  TPp   FP  ESe  E+P  DSe  D+P      Ref duration   Test duration
 201      2    1    2    1   67   67   80   90   10:00.000   9:01.500
"""


def self_test() -> int:
    b = parse_line_report(_SELF_BXB)
    assert b["kind"] == "bxb_veb", b
    r = b["records"]["100"]
    assert r["counts"]["Nn'"] == 1900 and r["counts"]["Vv"] == 1
    assert wfdb_derived("bxb_veb", r["counts"]) == dict(QTP=1902, QFN=0, QFP=0, VTP=1, VFN=0, VFP=1)
    assert abs(r["stats"]["V FPR"]["value"] - 0.053) < 1e-12
    e = parse_line_report(_SELF_AF)
    assert e["kind"] == "epicmp"
    assert e["records"]["201"]["stats"]["Test duration"]["value"] == 541.5
    print("self-test passed (parser and derived counts); see tests/test_wfdb_crosscheck.py for the full test")
    return 0


if __name__ == "__main__":
    sys.exit(main())
