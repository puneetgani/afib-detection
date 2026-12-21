"""EC57 comparison logic on synthetic annotations with hand-computed answers."""
import numpy as np
import pytest

from afib_detect import ec57 as E

FS = 360.0
W = int(round(0.15 * FS))          # 54 samples = 150 ms


def beats(start_s, end_s, rr_s=1.0):
    return np.round(np.arange(start_s, end_s, rr_s) * FS).astype(np.int64)


def test_bxb_perfect_and_learning_period():
    ref = beats(0, 600)
    r = E.bxb(ref, ref.copy(), FS, int(300 * FS), int(600 * FS))
    assert r["QTP"] == 300 and r["QFN"] == 0 and r["QFP"] == 0     # beats before 5 min are not scored
    assert r["qrs_se"] == 1.0 and r["qrs_ppv"] == 1.0


def test_bxb_missed_extra_and_window():
    ref = beats(300, 310)                       # 10 beats
    test = ref.copy()
    test[2] += W                                # exactly 150 ms late: still a match
    test[5] += W + 1                            # 1 sample beyond the window: miss + extra
    test = np.sort(np.r_[np.delete(test, 7), ref[9] + int(0.5 * FS)])   # drop beat 7, add an extra
    r = E.bxb(ref, test, FS, int(300 * FS), int(400 * FS))
    assert r["QTP"] == 8 and r["QFN"] == 2 and r["QFP"] == 2


def test_bxb_start_boundary_rule():
    start = int(300 * FS)
    ref = np.array([start + 10, start + 400])
    early_match = np.array([start - 30, start + 400])        # 40 samples before ref -> counted as a match
    r = E.bxb(ref, early_match, FS, start, start + 1000)
    assert (r["QTP"], r["QFN"], r["QFP"]) == (2, 0, 0)
    ref2 = np.array([start + 400])
    early_extra = np.array([start - 30, start + 400])       # no reference partner -> not counted at all
    r = E.bxb(ref2, early_extra, FS, start, start + 1000)
    assert (r["QTP"], r["QFN"], r["QFP"]) == (1, 0, 0)


def test_bxb_unmatched_test_beat_just_after_start_not_counted():
    # 4.3.2 a): t within 150 ms after the start with no reference partner after the start is not counted
    s = int(300 * FS)
    r = E.bxb(np.array([s - 20, s + 300]), np.array([s + 10, s + 300]), FS, s, s + 1000)
    assert (r["QTP"], r["QFN"], r["QFP"]) == (1, 0, 0)
    # beyond 150 ms after the start an unmatched test beat is an ordinary false positive
    r = E.bxb(np.array([s + 300]), np.array([s + W + 1, s + 300]), FS, s, s + 1000)
    assert (r["QTP"], r["QFN"], r["QFP"]) == (1, 0, 1)


def test_unreadable_segments_from_noise_annotations():
    # WFDB '~' subtype: bits 4-7 = unreadable, -1 = all unreadable; a segment ends at the next '~'
    samples = np.array([100, 200, 300, 400, 500, 600])
    symbols = ["~", "~", "~", "~", "N", "~"]
    subtypes = np.array([1, 0, 0x10, 0, 0, -1])        # noisy only, clean, unreadable, clean, beat, unreadable
    assert E._unreadable_noise(samples, symbols, subtypes, 1000) == [(300, 400), (600, 1000)]


def test_hr_error_reports_missing_device_measurements():
    ref = np.array([60.0, 60.0, 60.0, np.nan])
    dev = np.array([66.0, np.nan, 54.0, 70.0])
    r = E.hr_error(ref, dev)
    assert r["hr_ref_n"] == 3 and r["hr_device_missing"] == 1 and r["hr_n"] == 2
    assert r["hr_rms_bpm"] == pytest.approx(6.0) and r["hr_rms_pct"] == pytest.approx(10.0)


def test_nst_records_map_to_mitdb_subjects():
    assert E.source_subject("nstdb", "118e_6") == "mitdb/118"
    assert E.source_subject("ltafdb", "00") == "ltafdb/00"


def test_bxb_closer_than_next_rule():
    ref = np.array([1000, 1100])                  # 278 ms apart
    test = np.array([1050])                       # 50 from the first, 50 from the second: pairs with the first
    r = E.bxb(ref, test, FS, 0, 5000)
    assert (r["QTP"], r["QFN"], r["QFP"]) == (1, 1, 0)


def test_bxb_reference_vf_excluded():
    ref = beats(300, 310)
    vf = [(int(320 * FS), int(330 * FS))]
    test = np.r_[ref, beats(320, 330, 0.2)]       # detections inside reference VF are not counted
    r = E.bxb(ref, test, FS, int(300 * FS), int(400 * FS), ref_vf=vf)
    assert (r["QTP"], r["QFN"], r["QFP"]) == (10, 0, 0)


def test_af_compare_episodes_duration_delay():
    n = int(1000 * FS)
    ref = np.zeros(n, bool); ref[int(400 * FS):int(600 * FS)] = True
    test = np.zeros(n, bool)
    test[int(430 * FS):int(650 * FS)] = True      # detected 30 s late, runs 50 s long
    test[int(800 * FS):int(820 * FS)] = True      # false AF episode
    test[int(100 * FS):int(200 * FS)] = True      # inside the learning period: ignored
    r = E.af_compare(ref, test, FS, int(300 * FS))
    assert (r["ref_episodes"], r["test_episodes"], r["TPs"], r["TPp"], r["FP"]) == (1, 2, 1, 1, 1)
    assert r["dur_se"] == pytest.approx(170 / 200)
    assert r["dur_ppv"] == pytest.approx(170 / 240)
    assert r["detection_delays_s"] == [pytest.approx(30.0)]
    assert r["false_af_episodes"] == [(pytest.approx(800.0), pytest.approx(820.0))]


def test_af_episode_spanning_learning_period_is_clipped():
    n = int(1000 * FS)
    ref = np.zeros(n, bool); ref[int(200 * FS):int(400 * FS)] = True
    test = ref.copy()
    r = E.af_compare(ref, test, FS, int(300 * FS))
    assert r["ref_af_s"] == pytest.approx(100.0) and r["dur_se"] == 1.0 and r["detection_delays_s"] == [0.0]


def test_postprocess():
    y = np.array([0, 1, 0, 0, 1, 1, 1, 0, 1, 1, 1, 0], bool)
    # gap of 1 window inside AF is filled, then AF runs shorter than 3 windows are dropped
    out = E.postprocess(y, min_af=3, min_gap=2)
    assert out.astype(int).tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0]


def test_annotation_roundtrip(tmp_path):
    n = int(100 * FS)
    b = beats(0, 100)
    m = np.zeros(n, bool); m[int(30 * FS):int(60 * FS)] = True
    E.write_test_annotations(tmp_path, "rec", FS, b, m)
    tb, rs, ra = E.read_test_annotations(str(tmp_path / "rec"))
    assert np.array_equal(tb, b)
    assert np.array_equal(E.rhythm_mask(rs, ra, n, ("(AFIB",)), m)


def test_aggregates_gross_vs_average():
    rows = [{"af": dict(TPs=1, ref_episodes=1, TPp=1, test_episodes=1, overlap_s=90, ref_af_s=100, test_af_s=100,
                        ep_se=1.0, ep_ppv=1.0, dur_se=0.9, dur_ppv=0.9)},
            {"af": dict(TPs=0, ref_episodes=0, TPp=0, test_episodes=3, overlap_s=0, ref_af_s=0, test_af_s=10,
                        ep_se=np.nan, ep_ppv=0.0, dur_se=np.nan, dur_ppv=0.0)}]
    g = E.gross_af(rows)
    assert g["ep_ppv"] == pytest.approx(1 / 4) and g["dur_ppv"] == pytest.approx(90 / 110)
    a = E.average_af(rows)
    assert a["ep_se"] == 1.0 and a["ep_ppv"] == pytest.approx(0.5)


# ============================================================================ beat classes (4.2, 4.3, A.3.5.2)
def test_aami_mapping():
    assert "".join(E.aami_class(c) for c in "NLRB") == "N" * 4
    assert "".join(E.aami_class(c) for c in "aAJSejn") == "S" * 7   # EC57 4.2 / WFDB bxb: escapes are S
    assert "".join(E.aami_class(c) for c in "AaJS") == "SSSS"
    assert "".join(E.aami_class(c) for c in "VEr") == "VVV"
    assert E.aami_class("F") == "F"
    assert "".join(E.aami_class(c) for c in "/fQ?") == "QQQQ"


def _labelled(pairs, t0_s=300.0, dt_s=1.0):
    """pairs: [(ref_symbol | None, test_symbol | None)] placed dt_s apart; returns ref/test samples + symbols."""
    rs, rc, ts, tc = [], [], [], []
    for k, (r, t) in enumerate(pairs):
        s = int(round((t0_s + k * dt_s) * FS))
        if r is not None:
            rs.append(s); rc.append(r)
        if t is not None:
            ts.append(s + 5); tc.append(t)          # 14 ms jitter: inside the match window
    return np.array(rs, np.int64), rc, np.array(ts, np.int64), tc


def test_bxb_classes_every_cell_and_formulas():
    mit = dict(N="L", S="A", V="V", F="F", Q="/")   # reference written with MIT-BIH symbols
    readable = [(mit[R], c.upper()) for R in "NSVFQ" for c in "nsvfq"]      # 25 beat-beat pairs
    readable += [(mit[R], None) for R in "NSVFQ"]                          # No So Vo Fo Qo
    readable += [(None, c) for c in "NSVFQ"]                               # On Os Ov Of Oq
    unread = [(mit[R], None) for R in "NSVFQ"] + [(None, c) for c in "NSVFQ"]   # Rx and Xc
    pairs = readable + unread
    rs, rc, ts, tc = _labelled(pairs)
    a = int(round((300 + len(readable) - 0.5) * FS))
    seg = [(a, int(round((300 + len(pairs)) * FS)))]
    r = E.bxb_classes(rs, rc, ts, tc, FS, int(300 * FS), int(400 * FS), unreadable=seg)
    m = r["matrix"]
    assert m[:5, :7].tolist() == [[1] * 7] * 5             # every N/S/V/F/Q x n/s/v/f/q/o/x cell once
    assert m[5:, :5].tolist() == [[1] * 5] * 2             # On..Oq, Xn..Xq
    assert m[5:, 5:].sum() == 0
    assert r["cells"]["Fv"] == 1 and r["cells"]["Qs"] == 1
    assert (r["QTP"], r["QFN"], r["QFP"]) == (25, 10, 10)
    # VEB: Fv and Qv in neither VTP nor VFP
    assert (r["VTP"], r["VFN"], r["VFP"], r["VTN"]) == (1, 6, 4, 24)
    assert r["veb_se"] == pytest.approx(1 / 7) and r["veb_ppv"] == pytest.approx(1 / 5)
    assert r["veb_fpr"] == pytest.approx(4 / 28)
    # SVEB: Qs in neither SVTP nor SVFP
    assert (r["SVTP"], r["SVFN"], r["SVFP"], r["SVTN"]) == (1, 6, 5, 24)
    assert r["sveb_se"] == pytest.approx(1 / 7) and r["sveb_ppv"] == pytest.approx(1 / 6)
    assert r["sveb_fpr"] == pytest.approx(5 / 29)
    # shutdown
    assert r["pct_beats_missed_shutdown"] == pytest.approx(5 / 35)
    assert r["pct_ns_missed_shutdown"] == pytest.approx(2 / 14)
    assert r["pct_v_missed_shutdown"] == pytest.approx(1 / 7)
    assert r["pct_f_missed_shutdown"] == pytest.approx(1 / 7)


def test_bxb_classes_fusion_and_q_exclusions():
    rs, rc, ts, tc = _labelled([("F", "V"), ("Q", "V"), ("Q", "S"), ("N", "N")])
    r = E.bxb_classes(rs, rc, ts, tc, FS, int(300 * FS), int(400 * FS))
    assert (r["VTP"], r["VFP"], r["SVTP"], r["SVFP"]) == (0, 0, 0, 0)
    assert np.isnan(r["veb_ppv"]) and np.isnan(r["sveb_ppv"]) and np.isnan(r["veb_se"])
    assert r["veb_fpr"] == 0.0 and r["QTP"] == 4


def test_bxb_classes_test_beats_in_reference_vf_not_counted():
    rs, rc, ts, tc = _labelled([("N", "N"), (None, "V"), (None, "V"), ("N", "N")])
    vf = [(int(300.5 * FS), int(302.5 * FS))]
    r = E.bxb_classes(rs, rc, ts, tc, FS, int(300 * FS), int(400 * FS), ref_vf=vf)
    assert r["cells"]["Nn"] == 2 and r["QFP"] == 0 and r["cells"]["Ov"] == 0


def test_bxb_and_bxb_classes_share_pairing():
    rng = np.random.default_rng(1)
    s, e = int(300 * FS), int(900 * FS)
    ref = np.sort(rng.choice(np.arange(int(290 * FS), e), 500, replace=False))
    keep = rng.random(len(ref)) > 0.1
    test = np.r_[ref[keep] + rng.integers(-70, 70, keep.sum()), rng.integers(int(299 * FS), e, 40)]
    rng.shuffle(test)                                       # unsorted input is allowed
    vf = [(int(500 * FS), int(520 * FS))]
    un = [(int(600 * FS), int(640 * FS))]
    rc = rng.choice(list("NLAVF/"), len(ref)).tolist()
    tc = rng.choice(list("NSV"), len(test)).tolist()
    a = E.bxb(ref, test, FS, s, e, vf, un)
    b = E.bxb_classes(ref, rc, test, tc, FS, s, e, vf, un)
    assert a["QFN"] > 0 and a["QFP"] > 0 and a["Nx"] > 0 and a["Xn"] > 0
    for k in ("QTP", "QFN", "QFP"):
        assert a[k] == b[k]
    assert a["Nx"] == b["matrix"][:5, 6].sum() and a["Xn"] == b["matrix"][6, :5].sum()
    assert a["pct_beats_missed_shutdown"] == pytest.approx(b["pct_beats_missed_shutdown"])


# ============================================================================ run-by-run (4.4, A.3.5.3)
def _seq(groups):
    """groups: [(ref string, test string)]; one label per second, groups separated by an N/N beat."""
    ref, test = "", ""
    for r, t in groups:
        assert len(r) == len(t)
        ref += r + "N"; test += t + "N"
    times = np.round((np.arange(len(ref)) + 1.0) * FS).astype(np.int64)
    return times, list(ref), times + 3, list(test)


def test_run_matrices_couplet_short_long_and_split_run():
    times, rc, tt, tc = _seq([
        ("VV", "VV"),              # couplet detected            -> S22, P22
        ("VF", "VN"),              # couplet seen as a single    -> S21, P11
        ("VVVV", "VVNV"),          # short run split by device   -> S42; test runs VV -> P22, V -> P11
        ("VVVVVVVV", "VVVVVVVV"),  # long run                    -> S66, P66
        ("N", "V"),                # false single                -> P01
        ("NN", "VV"),              # false couplet               -> P02
        ("V", "N"),                # missed single               -> S10
    ])
    r = E.run_compare(times, rc, tt, tc, FS, 0, int(100 * FS), "V")
    S, P = r["S"], r["P"]
    expS = np.zeros((7, 7), int); expP = np.zeros((7, 7), int)
    for i, j in [(2, 2), (2, 1), (4, 2), (6, 6), (1, 0)]:
        expS[i, j] += 1
    for i, j in [(2, 2), (1, 1), (2, 2), (1, 1), (6, 6), (0, 1), (0, 2)]:
        expP[i, j] += 1
    assert S.tolist() == expS.tolist() and P.tolist() == expP.tolist()
    assert (r["n_ref_runs"], r["n_test_runs"]) == (5, 7)
    assert (r["CTPs"], r["CFN"], r["CTPp"], r["CFP"]) == (1, 1, 2, 1)
    assert (r["STPs"], r["SFN"], r["STPp"], r["SFP"]) == (0, 1, 0, 0)
    assert (r["LTPs"], r["LFN"], r["LTPp"], r["LFP"]) == (1, 0, 1, 0)
    assert r["couplet_se"] == 0.5 and r["couplet_ppv"] == pytest.approx(2 / 3)
    assert r["short_se"] == 0.0 and np.isnan(r["short_ppv"])
    assert r["long_se"] == 1.0 and r["long_ppv"] == 1.0


def test_run_short_run_formulas():
    times, rc, tt, tc = _seq([("VVVV", "VVVN"), ("VVVVV", "VVVVV"), ("NNN", "VVV")])
    r = E.run_compare(times, rc, tt, tc, FS, 0, int(100 * FS), "V")
    assert r["S"][4, 3] == 1 and r["S"][5, 5] == 1 and r["P"][3, 3] == 1 and r["P"][0, 3] == 1
    assert (r["STPs"], r["SFN"], r["STPp"], r["SFP"]) == (2, 0, 2, 1)   # S43 counts as a true positive


def test_runs_cut_by_unreadable_segment_and_test_period():
    times, rc, tt, tc = _seq([("VVVV", "VVVV")])           # V at 1..4 s
    un = [(int(2.4 * FS), int(2.6 * FS))]
    r = E.run_compare(times, rc, tt, tc, FS, 0, int(100 * FS), "V", unreadable=un)
    assert r["n_ref_runs"] == 2 and r["S"][2, 2] == 2
    r = E.run_compare(times, rc, tt, tc, FS, int(2.5 * FS), int(100 * FS), "V")
    assert r["n_ref_runs"] == 1 and r["S"][2, 2] == 1          # beats before the test period are not used


def test_vf_segment_is_ve_long_run():
    # reference: N .. V [VF 10-20 s] N .. ; [VF 40-50 s]; device labels beats in the 1st VF 'V', in the 2nd 'N'
    ref_t = np.round(np.r_[np.arange(1, 9), 9, np.arange(21, 39), np.arange(51, 60)] * FS).astype(np.int64)
    ref_c = ["N"] * 8 + ["V"] + ["N"] * 18 + ["N"] * 9
    vf = [(int(10 * FS), int(20 * FS)), (int(40 * FS), int(50 * FS))]
    tst_t = np.round(np.r_[np.arange(1, 9), 9, np.arange(10.2, 20, 0.5), np.arange(21, 39),
                           np.arange(40.2, 50, 0.5), np.arange(51, 60)] * FS).astype(np.int64)
    tst_c = ["N"] * 8 + ["N"] + ["V"] * 20 + ["N"] * 18 + ["N"] * 20 + ["N"] * 9
    r = E.run_compare(ref_t, ref_c, tst_t, tst_c, FS, 0, int(60 * FS), "V", ref_long=vf)
    assert r["n_ref_runs"] == 2                              # the V at 9 s joins the first VF segment
    assert r["S"][6, 6] == 1 and r["S"][6, 0] == 1 and r["P"][6, 6] == 1
    assert (r["LTPs"], r["LFN"], r["LTPp"], r["LFP"]) == (1, 1, 1, 0)
    assert r["long_se"] == 0.5 and r["long_ppv"] == 1.0


def test_af_segment_is_sve_long_run():
    # reference beats at 1 s; AF from 100 to 200 s (its beats are 'N'); an 'S' at 99 s joins the AF run;
    # a separate SVE couplet at 250-251 s
    t = np.round(np.arange(1, 300) * FS).astype(np.int64)
    rc = ["N"] * len(t)
    rc[98] = "S"; rc[249] = "S"; rc[250] = "S"
    tc = ["N"] * len(t)
    ref_af = [(int(100 * FS), int(200 * FS))]
    dev_af = [(int(105 * FS), int(190 * FS))]
    r = E.run_compare(t, rc, t + 3, tc, FS, 0, int(300 * FS), "S", ref_long=ref_af, test_long=dev_af)
    assert r["n_ref_runs"] == 2 and r["n_test_runs"] == 1
    assert r["S"][6, 6] == 1 and r["S"][2, 0] == 1 and r["P"][6, 6] == 1
    assert r["long_se"] == 1.0 and r["long_ppv"] == 1.0 and r["couplet_se"] == 0.0
    r = E.run_compare(t, rc, t + 3, tc, FS, 0, int(300 * FS), "S", ref_long=ref_af)   # no device AF output
    assert r["S"][6, 0] == 1 and r["long_se"] == 0.0 and r["n_test_runs"] == 0


def test_s_runs_broken_by_v_beats():
    times, rc, tt, tc = _seq([("SSVS", "SSVS")])
    r = E.run_compare(times, rc, tt, tc, FS, 0, int(100 * FS), "S")
    assert r["n_ref_runs"] == 2 and r["S"][2, 2] == 1 and r["S"][1, 1] == 1


# ============================================================================ aggregates and annotation files
def test_class_and_run_aggregates():
    rs, rc, ts, tc = _labelled([("V", "V"), ("V", "N"), ("N", "N")])
    r1 = E.bxb_classes(rs, rc, ts, tc, FS, int(300 * FS), int(400 * FS))      # veb_se 1/2
    rs, rc, ts, tc = _labelled([("V", "V"), ("V", "V"), ("V", "V"), ("V", "V"), ("N", "V")])
    r2 = E.bxb_classes(rs, rc, ts, tc, FS, int(300 * FS), int(400 * FS))      # veb_se 1, veb_ppv 4/5
    rows = [{"beat_class": r1}, {"beat_class": r2}]
    g, a = E.gross_beat_class(rows), E.average_beat_class(rows)
    assert g["veb_se"] == pytest.approx(5 / 6) and a["veb_se"] == pytest.approx(0.75)
    assert g["veb_ppv"] == pytest.approx(5 / 6) and a["veb_ppv"] == pytest.approx(0.9)
    ci = E.bootstrap_ci(rows, E.gross_beat_class, n_boot=50)
    assert set(ci) == set(g) and ci["veb_se"][0] <= g["veb_se"] <= ci["veb_se"][1]

    times, c1, tt, t1 = _seq([("VV", "VV")])
    times2, c2, tt2, t2 = _seq([("VV", "VN"), ("VV", "VV"), ("VV", "VV")])
    q1 = E.run_compare(times, c1, tt, t1, FS, 0, int(100 * FS), "V")
    q2 = E.run_compare(times2, c2, tt2, t2, FS, 0, int(100 * FS), "V")
    rows = [{"runs_v": q1}, {"runs_v": q2}]
    assert E.gross_runs(rows)["couplet_se"] == pytest.approx(3 / 4)
    assert E.average_runs(rows)["couplet_se"] == pytest.approx((1 + 2 / 3) / 2)
    assert set(E.bootstrap_ci(rows, E.gross_runs, n_boot=20)) == set(E.gross_runs(rows))


def test_class_annotation_roundtrip(tmp_path):
    n = int(100 * FS)
    b = beats(0, 100)
    cls = np.array(["N", "S", "V", "L", "A"] * 20)[:len(b)]
    m = np.zeros(n, bool); m[int(30 * FS):int(60 * FS)] = True
    E.write_test_annotations_classes(tmp_path, "rec", FS, b, cls, m)
    tb, sym, rs, ra = E.read_test_annotations_classes(str(tmp_path / "rec"))
    assert np.array_equal(tb, b)
    assert sym == E.aami_classes(cls).tolist()               # written as AAMI classes: L -> N, A -> S
    assert np.array_equal(E.rhythm_mask(rs, ra, n, ("(AFIB",)), m)
    tb2, _, _ = E.read_test_annotations(str(tmp_path / "rec"))   # the original reader still works
    assert np.array_equal(tb2, b)


# ----------------------------------------------------------------------------- rxr port (4.4)
def _stream(items):
    """[(time, sym) or (time, '+', aux)] -> rxr annotation stream."""
    return [E._RxrAnn(t, c, 0, x[0] if x else "") for t, c, *x in items]


def test_rxr_port_identical_files_give_diagonal_matrices():
    fs, st = 360.0, 0
    ref = _stream([(1000, "N"), (1300, "V"), (1600, "V"), (1900, "N"), (2200, "A"), (2500, "N"),
                   (2800, "V"), (3100, "V"), (3400, "V"), (3700, "N")])
    out = E.rxr_compare_all(ref, list(ref), fs, st)
    v, s = out["V"], out["S"]
    assert v["S"][2, 2] == 1 and v["S"][3, 3] == 1 and v["S"].sum() == 2
    assert (v["P"] == v["S"]).all()
    assert s["S"][1, 1] == 1 and s["S"].sum() == 1
    assert v["couplet_se"] == 1.0 and v["short_ppv"] == 1.0


def test_rxr_port_af_beats_are_sveb_and_a_pvc_splits_the_run():
    """Inside (AFIB, N beats count as S; the AF onset is a > 5 run; a PVC ends it and the next S starts a run."""
    fs, st = 360.0, 0
    ref = _stream([(500, "N"), (900, "+", "(AFIB"), (1000, "N"), (1300, "N"), (1600, "V"), (1900, "N"),
                   (2200, "N"), (2500, "N"), (2600, "+", "(N"), (2800, "N"), (3100, "N")])
    tst = _stream([(500, "N"), (1000, "N"), (1300, "N"), (1600, "V"), (1900, "N"), (2200, "N"), (2500, "N"),
                   (2800, "N"), (3100, "N")])           # device: no AF, no SVEB
    s = E.rxr_compare_all(ref, tst, fs, st)["S"]
    # reference SVE runs: AF onset run (length 6) ended by the PVC, then 3 AF beats (length 3) ended by N after (N
    assert s["S"][6, 0] == 1 and s["S"][3, 0] == 1 and s["S"].sum() == 2
    assert s["P"].sum() == 0 and s["LFN"] == 1 and s["SFN"] == 1


def test_rxr_port_afl_counts_as_af_like_rxr():
    fs, st = 360.0, 0
    ref = _stream([(500, "N"), (900, "+", "(AFL"), (1000, "N"), (1300, "N"), (1600, "+", "(N"), (1900, "N")])
    s = E.rxr_compare_all(ref, list(ref), fs, st)["S"]
    assert s["S"][6, 6] == 1 and s["S"].sum() == 1
