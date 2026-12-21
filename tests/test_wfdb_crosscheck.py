"""WFDB cross-check parser / comparison (no WFDB tools needed) and AHA DB readiness (synthetic stubs only)."""
import json
import os
import stat
from pathlib import Path

import numpy as np
import pytest
import wfdb

import wfdb_crosscheck as X
from afib_detect import ec57 as E

FS = 360.0

# ----------------------------------------------------------------------------- synthetic line-format text
BXB_VEB = """\
Record  Nn'  Vn'  Fn'  On'  Nv   Vv  Fv' Ov' No' Vo' Fo'  Q Se   Q +P   V Se   V +P  V FPR
 105    2036     2    1    4    78    27    4   39    7    0    0  99.68  98.04  93.10  18.75  5.422
Sum     2036     2    1    4    78    27    4   39    7    0    0
Gross                                                             99.68  98.04  93.10  18.75  5.422
"""
BXB_VEB_NOHEADER = " 100    1900     0    0    0     1     1    0    0    0    0    0 100.00 100.00 100.00  50.00  0.053\n"
BXB_SVEB = """\
Record  Nn'  Sn'  Vn'  On'  Ns   Ss   Vs   Os  No' So' Vo'  Q Se   Q +P  SV Se  SV +P SV FPR
 100    1871     0    1    0     0   29    0    0    1    0    0  99.95 100.00 100.00 100.00  0.000
"""
RXR = """\
Record  CTs  CFN  CTp  CFP  STs  SFN  STp  SFP  LTs  LFN  LTp  LFP  CSe  C+P  SSe  S+P  LSe  L+P
 AH8006   1    1    1    9    2    1    2    6    1    1    2    5   50   10   67   25   50   29
 AH8010   0    0    0    0    0    0    0    0    0    0    0    0    -    -    -    -    -    -
"""
EPICMP = """\
Record  TPs   FN  TPp   FP  ESe  E+P  DSe  D+P  Ref duration  Test duration
 201      2    1    2    1   67   67   80   90   10:00.000   9:01.500
 100      0    0    0    0    -    -    -    -    0:00.000    0:00.000
Sum       2    1    2    1                       10:00.000   9:01.500
"""
SHUTDOWN = """\
Record   Nx   Vx   Fx   Qx  %beats  %N  %V  %F  time
 AH8006   3    0    0    0   0.26  0.32  0.00  -  16 sec
"""


def test_parse_bxb_veb_with_header_and_summary_lines():
    p = X.parse_line_report(BXB_VEB)
    assert p["kind"] == "bxb_veb" and list(p["records"]) == ["105"]          # Sum / Gross ignored
    c = p["records"]["105"]["counts"]
    assert c["Nn'"] == 2036 and c["Ov'"] == 39 and c["Fo'"] == 0
    s = p["records"]["105"]["stats"]
    assert s["V +P"]["value"] == 18.75 and s["V +P"]["decimals"] == 2 and s["V FPR"]["value"] == 5.422
    d = X.wfdb_derived("bxb_veb", c)
    assert d == dict(QTP=2036 + 2 + 1 + 78 + 27 + 4, QFN=7, QFP=4 + 39, VTP=27, VFN=2, VFP=78 + 39)
    # the printed statistics follow from the derived counts (EC57 A.3.5.2, Table A.2 example)
    assert round(100 * d["VTP"] / (d["VTP"] + d["VFN"]), 2) == 93.10
    assert round(100 * d["VTP"] / (d["VTP"] + d["VFP"]), 2) == 18.75


def test_parse_without_header_uses_kind_defaults():
    assert X.parse_line_report(BXB_VEB_NOHEADER)["records"]["100"]["counts"].get("c0") == 1900
    p = X.parse_line_report(BXB_VEB_NOHEADER, kind="bxb_veb")
    assert p["records"]["100"]["counts"]["Nn'"] == 1900 and p["records"]["100"]["stats"]["V FPR"]["value"] == 0.053


def test_parse_sveb_rxr_epicmp_shutdown():
    sv = X.parse_line_report(BXB_SVEB)
    assert sv["kind"] == "bxb_sveb" and X.wfdb_derived("bxb_sveb", sv["records"]["100"]["counts"]) == \
        dict(SVTP=29, SVFN=0, SVFP=0)
    r = X.parse_line_report(RXR)
    assert r["kind"] == "rxr"
    a = r["records"]["AH8006"]
    assert a["counts"]["LTp"] == 2 and a["stats"]["L+P"]["value"] == 29      # integer % not taken as a count
    assert X.wfdb_derived("rxr", a["counts"])["CTPs"] == 1
    assert all(v is None for v in r["records"]["AH8010"]["stats"].values())
    e = X.parse_line_report(EPICMP)
    assert e["kind"] == "epicmp" and set(e["records"]) == {"201", "100"}
    st = e["records"]["201"]["stats"]
    assert st["ESe"]["value"] == 67 and st["Ref duration"]["value"] == 600.0 and st["Test duration"]["value"] == 541.5
    sd = X.parse_line_report(SHUTDOWN)
    assert sd["kind"] == "bxb_shutdown" and sd["records"]["AH8006"]["counts"]["Nx"] == 3
    assert sd["records"]["AH8006"]["stats"]["Shutdown time"]["value"] == 16


def test_parse_value():
    assert X.parse_value("-") is None
    assert X.parse_value("1:02:03.5")["value"] == 3723.5
    assert X.parse_value("99.68")["decimals"] == 2


def test_self_test_mode():
    assert X.main(["--self-test"]) == 0


# ----------------------------------------------------------------------------- comparison vs Python results
def _python_record():
    """A Python result row for one synthetic record, made with the real ec57 functions."""
    start, end = int(300 * FS), int(600 * FS)
    ref = np.round(np.arange(300.5, 599, 1.0) * FS).astype(np.int64)
    rcls = np.array(["N"] * len(ref), dtype=object)
    rcls[[10, 50, 51, 120]] = "V"
    rcls[[30, 31, 200]] = "A"
    rcls[[90]] = "F"
    test = ref.copy()
    tcls = rcls.copy()
    tcls[120] = "N"                    # missed VEB
    tcls[200] = "N"                    # missed SVEB
    tcls[70] = "V"                     # false VEB
    test = np.delete(test, 150); tcls = np.delete(tcls, 150)                 # missed beat
    test = np.r_[test, ref[160] + int(0.5 * FS)]; tcls = np.r_[tcls, ["N"]]  # extra beat
    bc = E.bxb_classes(ref, rcls, test, tcls, FS, start, end)
    rv = E.run_compare(ref, rcls, test, tcls, FS, start, end, "V")
    rs = E.run_compare(ref, rcls, test, tcls, FS, start, end, "S")
    r_af = np.zeros(end, bool); r_af[int(350 * FS):int(400 * FS)] = True
    t_af = np.zeros(end, bool); t_af[int(355 * FS):int(400 * FS)] = True; t_af[int(500 * FS):int(520 * FS)] = True
    af = E.af_compare(r_af, t_af, FS, start)
    q = {k: bc[k] for k in ("QTP", "QFN", "QFP", "qrs_se", "qrs_ppv")}
    return dict(db="mitdb", rec="900", fs=FS, **q, af=af, afib_only=af, beat_class=bc, runs_v=rv, runs_s=rs)


def _fmt(v, nd=2):
    return "-" if v is None or not np.isfinite(v) else f"{100 * v:.{nd}f}"


def _mmss(s):
    return f"{int(s // 60)}:{s % 60:06.3f}"


def _wfdb_text(py, perturb=False):
    """Line-format text as the WFDB programs would print it for the Python result (optionally perturbed)."""
    m = py["beat_class"]["matrix"]
    cell = lambda kind, n: X.python_cell(m, kind, n)
    veb = X.DEFAULT_COUNT_NAMES["bxb_veb"]
    vals = [cell("bxb_veb", n) for n in veb]
    if perturb:
        vals[veb.index("Vv")] -= 1; vals[veb.index("Vn'")] += 1
    b = py["beat_class"]
    bxb = ("Record  " + "  ".join(veb) + "  Q Se   Q +P   V Se   V +P  V FPR\n"
           + f" {py['rec']} " + " ".join(map(str, vals)) + " "
           + " ".join([_fmt(b["qrs_se"]), _fmt(b["qrs_ppv"]), _fmt(b["veb_se"]), _fmt(b["veb_ppv"]),
                       _fmt(b["veb_fpr"], 3)]) + "\n")
    sv = X.DEFAULT_COUNT_NAMES["bxb_sveb"]
    sd = ("Record  " + "  ".join(sv) + "  Q Se   Q +P  SV Se  SV +P SV FPR\n"
          + f" {py['rec']} " + " ".join(str(cell("bxb_sveb", n)) for n in sv) + " "
          + " ".join([_fmt(b["qrs_se"]), _fmt(b["qrs_ppv"]), _fmt(b["sveb_se"]), _fmt(b["sveb_ppv"]),
                      _fmt(b["sveb_fpr"], 3)]) + "\n")

    def runs(r):
        ks = ["CTPs", "CFN", "CTPp", "CFP", "STPs", "SFN", "STPp", "SFP", "LTPs", "LFN", "LTPp", "LFP"]
        ss = ["couplet_se", "couplet_ppv", "short_se", "short_ppv", "long_se", "long_ppv"]
        return ("Record  " + "  ".join(X.DEFAULT_COUNT_NAMES["rxr"]) + "  CSe  C+P  SSe  S+P  LSe  L+P\n"
                + f" {py['rec']} " + " ".join(str(r[k]) for k in ks) + " " + " ".join(_fmt(r[k], 0) for k in ss)
                + "\n")
    a = py["af"]
    af = ("Record  TPs   FN  TPp   FP  ESe  E+P  DSe  D+P  Ref duration  Test duration\n"
          + f" {py['rec']} {a['TPs']} {a['FN']} {a['TPp']} {a['FP']} "
          + " ".join(_fmt(a[k], 0) for k in ("ep_se", "ep_ppv", "dur_se", "dur_ppv"))
          + f" {_mmss(a['ref_af_s'])} {_mmss(a['test_af_s'])}\n")
    return {"bxb.out": bxb, "sd.out": sd, "vruns.out": runs(py["runs_v"]), "sruns.out": runs(py["runs_s"]),
            "af.out": af}


def test_compare_consistent_outputs_all_match():
    py = _python_record()
    rows, problems = X.check_record("mitdb", "900", py, dict(files=_wfdb_text(py)))
    assert not problems
    bad = [r for r in rows if not r["match"]]
    assert not bad, bad
    stats = {(r["report"], r["statistic"]) for r in rows}
    for need in [("bxb_veb", "QTP"), ("bxb_veb", "VFP"), ("bxb_veb", "V +P"), ("bxb_sveb", "SVTP"),
                 ("rxr_v", "CTPs"), ("rxr_s", "LTPp"), ("epicmp/af", "TPs"), ("epicmp/af", "Ref duration (s)")]:
        assert need in stats
    # sanity: the synthetic case actually exercises errors
    b = py["beat_class"]
    assert b["QFN"] == 1 and b["QFP"] == 1 and b["VFN"] == 1 and b["VFP"] == 1 and b["SVFN"] == 1
    assert py["af"]["FP"] == 1


def test_compare_detects_discrepancy():
    py = _python_record()
    rows, _ = X.check_record("mitdb", "900", py, dict(files=_wfdb_text(py, perturb=True)))
    bad = {r["statistic"] for r in rows if not r["match"] and r["primary"]}
    assert {"VTP", "VFN"} <= bad
    assert "QTP" not in bad                    # moving a beat from Vv to Vn' keeps it detected


def test_compare_missing_file_reported():
    py = _python_record()
    files = _wfdb_text(py)
    del files["af.out"]
    _, problems = X.check_record("mitdb", "900", py, dict(files=files))
    assert problems == ["af.out not produced"]


# ----------------------------------------------------------------------------- tool discovery / runner
def _fake_tool(d: Path, name: str, body: str = "exit 0"):
    p = d / name
    p.write_text("#!/bin/sh\n" + body + "\n")
    p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return p


def test_find_tools_order_and_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "LOCAL_BIN", tmp_path / "none")   # ignore a real local WFDB build
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(); b.mkdir()
    _fake_tool(a, "bxb"); _fake_tool(b, "bxb"); _fake_tool(b, "rxr")
    t = X.find_tools(str(a), env={"WFDB_BIN": str(b), "PATH": ""})
    assert t["bxb"] == str(a / "bxb") and t["rxr"] == str(b / "rxr")
    with pytest.raises(X.ToolsMissing, match="epicmp"):
        X.require_tools(t)


def test_main_exits_with_instructions_when_tools_missing(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("WFDB_BIN", raising=False)
    monkeypatch.setattr(X, "LOCAL_BIN", tmp_path / "none")
    oj, om = tmp_path / "x.json", tmp_path / "x.md"
    assert X.main(["--wfdb-bin", str(tmp_path), "--out-json", str(oj), "--out-md", str(om)]) == 2
    err = capsys.readouterr().err
    assert "bxb" in err and "does not download or build" in err
    assert json.loads(oj.read_text())["status"] == "not_run" and "not run" in om.read_text()


def test_run_record_with_fake_tools(tmp_path):
    """run_record copies the files, runs each command template, saves and returns the line-format outputs."""
    py = _python_record()
    texts = _wfdb_text(py)
    bindir = tmp_path / "bin"; bindir.mkdir()
    for name, outs in X.OUTPUT_FILES.items():
        body = ['test -f "$WFDB/900.hea" && test -f 900.atr && test -f 900.ec57 || exit 3']
        # the template puts the output file names last: write them there
        if outs[1]:
            body.append(f'eval o1=\\${{$(($#-1))}}; eval o2=\\${{$#}}')
            body.append(f"cat > \"$o1\" <<'EOF'\n{texts[outs[0]]}EOF")
            body.append(f"cat > \"$o2\" <<'EOF'\n{texts[outs[1]]}EOF")
        else:
            body.append('eval o1=\\${$#}')
            body.append(f"cat > \"$o1\" <<'EOF'\n{texts[outs[0]]}EOF")
        _fake_tool(bindir, name, "\n".join(body))
    data = tmp_path / "data" / "mitdb"; data.mkdir(parents=True)
    ann = tmp_path / "ann" / "mitdb"; ann.mkdir(parents=True)
    for f in (data / "900.hea", data / "900.atr", ann / "900.ec57"):
        f.write_text("stub")
    tools = X.find_tools(str(bindir), env={"PATH": ""})
    run = X.run_record("mitdb", "900", tmp_path / "ann", tmp_path / "data", tools, X.DEFAULT_COMMANDS,
                       tmp_path / "raw")
    assert [l["returncode"] for l in run["log"]] == [0, 0, 0], run["log"]
    assert run["log"][0]["cmd"] == "bxb -r 900 -a atr ec57 -L bxb.out sd.out"
    assert (tmp_path / "raw" / "af.out").read_text() == texts["af.out"]
    rows, problems = X.check_record("mitdb", "900", py, run)
    assert not problems and all(r["match"] for r in rows)


def test_write_markdown(tmp_path):
    py = _python_record()
    rows, _ = X.check_record("mitdb", "900", py, dict(files=_wfdb_text(py, perturb=True)))
    res = dict(generated="2026-01-01T00:00:00", version="v2", annotation_dir="a", python_results="b",
               tools={t: None for t in X.TOOLS}, commands=X.DEFAULT_COMMANDS, problems={}, rows=rows,
               summary=dict(n_records=1, n_compared=1, n_with_problems=0, n_rows=len(rows),
                            n_primary=sum(r["primary"] for r in rows),
                            n_primary_mismatch=sum(r["primary"] and not r["match"] for r in rows),
                            n_secondary_mismatch=0))
    X.write_markdown(res, tmp_path / "x.md")
    md = (tmp_path / "x.md").read_text()
    assert "## Discrepancies" in md and "| 900 | bxb_veb | VTP |" in md
    json.dumps(res)                                         # JSON-serialisable


# ----------------------------------------------------------------------------- AHA DB readiness (stubs)
def _stub_root(tmp_path, aha=()):
    for db, recs in (("mitdb", ["100", "102", "105"]), ("nstdb", ["118e06", "bw"])):
        (tmp_path / db).mkdir(parents=True, exist_ok=True)
        (tmp_path / db / "RECORDS").write_text("\n".join(recs) + "\n")
    if aha:
        (tmp_path / "ahadb").mkdir()
        for r in aha:
            (tmp_path / "ahadb" / f"{r}.hea").write_text("stub\n")
    return tmp_path


def test_aha_record_list_matches_table_a1():
    r = E.AHA_RECORDS
    assert len(r) == 78 and len(set(r)) == 78
    assert "2202" not in r and "8205" not in r
    assert r[:2] == ("1201", "1202") and r[-1] == "8210" and "2201" in r and "8204" in r and "8206" in r
    assert sum(x.startswith("8") for x in r) == 9 and sum(x.startswith("2") for x in r) == 9
    assert E.AHA_RECORD_S == 35 * 60


def test_ec57_records_default_unchanged_and_aha_optional(tmp_path):
    root = _stub_root(tmp_path)
    base = [("mitdb", "100"), ("mitdb", "105"), ("nstdb", "118e06")]
    assert E.ec57_records(root) == base
    assert E.ec57_records(root, include_aha=True) == base        # no data/ahadb: nothing added
    assert E.aha_records(root) == []
    assert len(E.aha_missing(root)) == 78


def test_ec57_records_with_aha_stubs(tmp_path):
    root = _stub_root(tmp_path, aha=["1201", "2202", "8205", "8210", "9999"])
    assert E.aha_records(root) == ["1201", "8210"]                # paced and unknown IDs left out
    assert E.aha_records(root, include_paced=True) == ["1201", "8210", "2202", "8205"]
    assert E.ec57_records(root)[-1] == ("nstdb", "118e06")         # include_aha defaults to False
    assert E.ec57_records(root, include_aha=True)[-2:] == [("ahadb", "1201"), ("ahadb", "8210")]
    with_paced = E.ec57_records(root, include_paced=True, include_aha=True)
    assert ("mitdb", "102") in with_paced and ("ahadb", "2202") in with_paced and ("ahadb", "8205") in with_paced
    assert "1201" not in E.aha_missing(root) and len(E.aha_missing(root)) == 76
    assert E.source_subject("ahadb", "1201") == "ahadb/1201"


def test_score_record_on_synthetic_aha_style_record(tmp_path):
    """A 35-min, 250 Hz WFDB record in data/ahadb is scored by the unchanged EC57 code: 5-min learning period,
    and no reference AF (any device AF is a false AF episode)."""
    fs, n = 250, 35 * 60 * 250
    d = tmp_path / "ahadb"; d.mkdir()
    wfdb.wrsamp("1201", fs=fs, units=["mV", "mV"], sig_name=["ECG1", "ECG2"],
                p_signal=np.zeros((n, 2)), fmt=["16", "16"], write_dir=str(d))
    beats = np.arange(fs // 2, n - fs, fs).astype(np.int64)       # 60 bpm
    sym = ["N"] * len(beats)
    sym[400] = "V"
    wfdb.wrann("1201", "atr", beats, symbol=sym, fs=fs, write_dir=str(d))
    af = np.zeros(n, bool); af[int(600 * fs):int(660 * fs)] = True
    tcls = ["N"] * len(beats)
    tcls[400] = "V"
    E.write_test_annotations_classes(tmp_path / "out", "1201", fs, beats, tcls, af)
    s = E.score_record("ahadb", "1201", tmp_path, str(tmp_path / "out" / "1201"))
    assert s["test_period_s"] == pytest.approx(30 * 60)
    assert s["QFN"] == 0 and s["QFP"] == 0 and s["QTP"] == np.sum(beats >= 300 * fs)
    assert s["af"]["ref_episodes"] == 0 and s["af"]["FP"] == 1 and np.isnan(s["af"]["ep_se"])
    c = E.score_record_classes("ahadb", "1201", tmp_path, str(tmp_path / "out" / "1201"))
    assert c["beat_class"]["VTP"] == 1 and c["beat_class"]["VFP"] == 0
