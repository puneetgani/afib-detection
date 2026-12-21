"""The EC57 submission-report generator runs, writes every expected file, and its CSV numbers equal the frozen
evaluation results (results/ec57/ec57_results_v3.json)."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

RES = ROOT / "results" / "ec57" / "ec57_results_v3.json"
pytestmark = pytest.mark.skipif(not RES.exists() or not (ROOT / "data" / "mitdb").exists(),
                                reason="frozen EC57 results or reference data not available")

REPORTS = ["bxb_beat_by_beat", "bxb_sveb", "beat_matrix", "beat_matrix_condensed", "shutdown",
           "runs_ventricular", "runs_ventricular_table7_sensitivity", "runs_ventricular_table8_positive_predictivity",
           "runs_supraventricular", "runs_supraventricular_table7_sensitivity",
           "runs_supraventricular_table8_positive_predictivity", "af", "af_afl", "af_time_to_detection",
           "af_false_positive", "heart_rate"]
TXT = ["bxb_beat_by_beat", "bxb_sveb", "beat_matrix", "shutdown", "runs_ventricular", "runs_supraventricular", "af",
       "af_afl", "af_time_to_detection", "af_false_positive", "heart_rate"]
PACED = ["bxb_beat_by_beat", "bxb_sveb", "shutdown", "runs_ventricular", "runs_supraventricular", "af",
         "heart_rate"]


@pytest.fixture(scope="module")
def out(tmp_path_factory):
    import ec57_submission_report as R
    d = tmp_path_factory.mktemp("submission")
    assert R.main(["--out", str(d), "--date", "2000-01-01"]) == 0
    return d


@pytest.fixture(scope="module")
def frozen():
    return json.loads(RES.read_text())


def rows(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def row(path: Path, label: str, col: str = "Record") -> dict:
    return next(r for r in rows(path) if r[col] == label)


def pct(v) -> float:
    return round(100 * v, 4)


def test_every_expected_file_exists(out):
    for pre in ("mitdb", "nstdb"):
        for r in REPORTS:
            assert (out / f"{pre}_{r}.csv").is_file(), f"{pre}_{r}.csv"
        for r in TXT:
            assert (out / f"{pre}_{r}.txt").is_file(), f"{pre}_{r}.txt"
    for r in PACED:
        assert (out / f"paced_{r}.csv").is_file() and (out / f"paced_{r}.txt").is_file()
    for f in ("EC57_Algorithm_Test_Report.pdf", "README.md", "MANIFEST.sha256", "summary_key_statistics.csv",
              "summary_key_statistics.txt", "summary_key_statistics_heart_rate.csv"):
        assert (out / f).is_file(), f
    assert (out / "EC57_Algorithm_Test_Report.pdf").read_bytes()[:5] == b"%PDF-"


def test_txt_headers_name_device_database_and_table(out, frozen):
    t = (out / "mitdb_bxb_beat_by_beat.txt").read_text()
    assert frozen["model"] in t and "44 records" in t and "Table A.2" in t
    assert "Summary of results from 44 records" in t
    t = (out / "nstdb_af.txt").read_text()
    assert "12 records" in t and "Table A.4" in t


def test_key_numbers_equal_frozen_summary(out, frozen):
    s = frozen["summary"]
    for pre, sk in (("mitdb", "MIT-BIH"), ("nstdb", "NST")):
        bg, ba = s[sk]["beat_gross"], s[sk]["beat_average"]
        g = row(out / f"{pre}_bxb_beat_by_beat.csv", "Gross")
        a = row(out / f"{pre}_bxb_beat_by_beat.csv", "Average")
        for col, k in (("Q Se (%)", "qrs_se"), ("Q +P (%)", "qrs_ppv"), ("V Se (%)", "veb_se"),
                       ("V +P (%)", "veb_ppv"), ("V FPR (%)", "veb_fpr")):
            assert float(g[col]) == pytest.approx(pct(bg[k]), abs=1e-9)
            assert float(a[col]) == pytest.approx(pct(ba[k]), abs=1e-9)
        g = row(out / f"{pre}_bxb_sveb.csv", "Gross")
        assert float(g["S Se (%)"]) == pytest.approx(pct(bg["sveb_se"]), abs=1e-9)
        assert float(row(out / f"{pre}_heart_rate.csv", "Gross")["RMS error (bpm)"]) == pytest.approx(
            round(s[sk]["qrs_gross"]["hr_rms_bpm"], 4), abs=1e-9)
        rv = row(out / f"{pre}_runs_ventricular.csv", "Gross")
        for col, k in (("CSe (%)", "couplet_se"), ("C+P (%)", "couplet_ppv"), ("SSe (%)", "short_se"),
                       ("S+P (%)", "short_ppv"), ("LSe (%)", "long_se"), ("L+P (%)", "long_ppv")):
            v = s[sk]["runs_v_gross"][k]
            if v is None:
                assert rv[col] == "-"
            else:
                assert float(rv[col]) == pytest.approx(pct(v), abs=1e-9)
    ag = s["MIT-BIH"]["af_gross"]
    g = row(out / "mitdb_af.csv", "Gross")
    for col, k in (("ESe (%)", "ep_se"), ("E+P (%)", "ep_ppv"), ("DSe (%)", "dur_se"), ("D+P (%)", "dur_ppv")):
        assert float(g[col]) == pytest.approx(pct(ag[k]), abs=1e-9)
    # NST has no reference or device AF: statistics undefined
    assert row(out / "nstdb_af.csv", "Gross")["E+P (%)"] == "-"
    ks = {(r["Database"], r["Statistic"]): r for r in rows(out / "summary_key_statistics.csv")}
    assert float(ks[("MIT-BIH", "VEB sensitivity")]["Gross (%)"]) == pytest.approx(
        pct(s["MIT-BIH"]["beat_gross"]["veb_se"]), abs=1e-9)
    assert float(ks[("MIT-BIH", "VEB sensitivity")]["CI95 low (%)"]) == pytest.approx(
        pct(s["MIT-BIH"]["beat_gross_ci95"]["veb_se"][0]), abs=1e-9)


def test_bxb_sum_row_equals_summed_matrix(out, frozen):
    import ec57_submission_report as R
    for pre, db in (("mitdb", "mitdb"), ("nstdb", "nstdb")):
        recs = [r for r in frozen["records"] if r["db"] == db and not r["paced"]]
        M = sum(np.asarray(r["beat_class"]["matrix"]) for r in recs)
        c = R.condensed(M)
        srow = row(out / f"{pre}_bxb_beat_by_beat.csv", "Sum")
        for k in R.COND_KEYS:
            assert int(srow[k]) == c[k]
        # the condensed elements partition the defined cells of the matrix
        assert sum(c.values()) == int(M.sum() - M[5:, 5:].sum())
        # the per-record rows add up to the Sum row
        recrows = [r for r in rows(out / f"{pre}_bxb_beat_by_beat.csv") if r["Record"] not in
                   ("Sum", "Gross", "Average")]
        assert len(recrows) == len(recs)
        for k in R.COND_KEYS:
            assert sum(int(r[k]) for r in recrows) == int(srow[k])
        # full matrix CSV equals the summed matrix
        mrows = rows(out / f"{pre}_beat_matrix.csv")
        for i, r in enumerate(mrows):
            for j, col in enumerate("nsvfqox"):
                assert r[col] == ("-" if i >= 5 and j >= 5 else str(int(M[i, j])))


def test_af_episode_lists_match_frozen_counts(out, frozen):
    s = frozen["summary"]["MIT-BIH"]
    ttd = [r for r in rows(out / "mitdb_af_time_to_detection.csv")]
    recs = [r for r in frozen["records"] if r["db"] == "mitdb" and not r["paced"]]
    assert len(ttd) == sum(r["af"]["ref_episodes"] for r in recs)
    assert sum(r["Detected"] == "yes" for r in ttd) == s["detection_delay_s"]["n"]
    fp = [r for r in rows(out / "mitdb_af_false_positive.csv") if r["Record"] != "(none)"]   # placeholder row
    assert len(fp) == s["false_af_episodes"]


def test_manifest_covers_all_files(out):
    import hashlib
    lines = (out / "MANIFEST.sha256").read_text().splitlines()
    names = {ln.split("  ", 1)[1] for ln in lines}
    assert names == {p.name for p in out.iterdir() if p.is_file() and p.name != "MANIFEST.sha256"}
    for ln in lines:
        h, n = ln.split("  ", 1)
        assert hashlib.sha256((out / n).read_bytes()).hexdigest() == h
