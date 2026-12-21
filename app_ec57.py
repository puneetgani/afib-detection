"""EC57 / regulatory mode of the Streamlit app.

Everything shown here is read from the frozen evaluation outputs (results/ec57, results/beatclass, the device's
WFDB annotation files and docs/regulatory) - nothing is recomputed, so the app shows exactly what was scored.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import wfdb
from plotly.subplots import make_subplots

from afib_detect import ec57 as E
from afib_detect.data import data_root

ROOT = Path(__file__).resolve().parent
# palette: categorical slots in fixed order (validated default palette); text never wears series colours
C_NONAF, C_AF, C_N, C_S, C_V = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
C_AFL, C_GREY, C_INK, C_TEXT2, GRID = "#f2a600", "#bdbdbd", "#333333", "#666666", "#eeeeee"
CLASS_COLOR = {"N": C_N, "S": C_S, "V": C_V, "F": C_GREY, "Q": C_GREY}
VERSIONS = {
    "v2": dict(label="v2 · AF + beat classification (current)", results="results/ec57/ec57_results_v2.json",
               model="results/ec57/model_v2.json", ann="results/ec57/annotations_v2",
               report="docs/regulatory/EC57_REPORT_v2.md"),
    "v1": dict(label="v1 · AF only (superseded)", results="results/ec57/ec57_results.json",
               model="results/ec57/model.json", ann="results/ec57/annotations", report="docs/regulatory/EC57_REPORT.md"),
}
AF_KEYS = [("ep_se", "AF episode Se"), ("ep_ppv", "AF episode +P"), ("dur_se", "AF duration Se"),
           ("dur_ppv", "AF duration +P")]


# ----------------------------------------------------------------------------- loaders
@st.cache_data(show_spinner=False)
def load_json(rel: str) -> dict | None:
    p = ROOT / rel
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data(show_spinner=False)
def load_text(rel: str) -> str:
    p = ROOT / rel
    return p.read_text() if p.exists() else f"`{rel}` not found."


@st.cache_data(show_spinner=False, max_entries=8)
def reference(db: str, rec: str):
    r = E.load_reference(db, rec, data_root())
    return dict(fs=r.fs, n=r.n, beats=r.beats, sym=list(r.beat_symbols), rh_s=r.rhythm_s, rh_aux=list(r.rhythm_aux))


@st.cache_data(show_spinner=False, max_entries=8)
def device(ann_dir: str, db: str, rec: str):
    b, sym, rs, ra = E.read_test_annotations_classes(str(ROOT / ann_dir / db / rec))
    return dict(beats=np.asarray(b), sym=list(sym), rh_s=np.asarray(rs), rh_aux=list(ra))


@st.cache_data(show_spinner=False, max_entries=16)
def signal(db: str, rec: str, a: int, b: int):
    sig, _ = wfdb.rdsamp(str(data_root() / db / rec), channels=[0], sampfrom=a, sampto=b)
    return np.nan_to_num(sig[:, 0])


def pct(v, nd=1):
    return "–" if v is None or not np.isfinite(v) else f"{100 * v:.{nd}f} %"


def _p(v):
    return None if v is None or not np.isfinite(v) else round(100 * v, 1)


def mmss(s):
    return f"{int(s // 60)}:{int(s % 60):02d}"


def segments(rh_s, rh_aux, n):
    """[(label, start, end)] from rhythm annotations; the time before the first one is unlabelled ('?')."""
    out = []
    for k, (s, a) in enumerate(zip(rh_s, rh_aux)):
        if k == 0 and s > 0:
            out.append(("?", 0, int(s)))
        e = int(rh_s[k + 1]) if k + 1 < len(rh_s) else n
        out.append((a, int(s), e))
    return out or [("?", 0, n)]


def pair(ref_b, dev_b, w):
    """For each reference beat, index of the nearest device beat within w samples (-1 if none)."""
    out = np.full(len(ref_b), -1)
    if not len(dev_b):
        return out
    pos = np.searchsorted(dev_b, ref_b)
    for k, (r, p) in enumerate(zip(ref_b, pos)):
        cand = [c for c in (p - 1, p) if 0 <= c < len(dev_b)]
        c = min(cand, key=lambda c: abs(dev_b[c] - r))
        if abs(dev_b[c] - r) <= w:
            out[k] = c
    return out


# ----------------------------------------------------------------------------- views
def view_summary(ver, res, other):
    s = res["summary"]["MIT-BIH"]
    so = other["summary"]["MIT-BIH"] if other else None
    st.markdown(f"**Device under test:** `{res['model']}` · frozen operating point "
                f"{', '.join(f'{k}={v}' for k, v in res['operating_point'].items())} · MIT-BIH: 44 records "
                "(paced 102/104/107/217 reported separately) · 5-min learning period not scored.")
    cols = st.columns(4)
    for c, (k, name) in zip(cols, AF_KEYS):
        d, dc = None, "normal"
        if so:
            diff = (s["af_gross"][k] - so["af_gross"][k]) * 100
            d = f"{diff:+.1f} pts vs {'v1' if ver == 'v2' else 'v2'}"
            if abs(diff) < 0.05:
                d, dc = f"unchanged vs {'v1' if ver == 'v2' else 'v2'}", "off"
        c.metric(f"{name} (gross)", pct(s["af_gross"][k]), d, delta_color=dc,
                 delta_arrow="auto" if dc == "normal" else "off")
    cols = st.columns(6)
    q = s["qrs_gross"]
    nst = res["summary"]["NST"]
    cols[0].metric("QRS sensitivity", pct(q["qrs_se"], 2))
    cols[1].metric("QRS +P", pct(q["qrs_ppv"], 2))
    cols[2].metric("RMS heart-rate error", f"{q['hr_rms_bpm']:.1f} bpm")
    cols[3].metric("False AF episodes", f"{s['false_af_episodes']} · {nst['false_af_episodes']}",
                   help="MIT-BIH · NST (noise stress test)")
    if "beat_gross" in s:
        b = s["beat_gross"]
        cols[4].metric("VEB (PVC) Se · +P", f"{b['veb_se'] * 100:.1f} · {b['veb_ppv'] * 100:.1f}",
                       help="Percent, gross over the 44 MIT-BIH records.")
        cols[5].metric("SVEB Se · +P", f"{b['sveb_se'] * 100:.1f} · {b['sveb_ppv'] * 100:.1f}",
                       help="Percent. Reported for information; SVEB detection is not claimed.")
    else:
        cols[4].metric("VEB / SVEB", "not output", help="v1 writes every beat as N.")

    # v1 vs v2 AF statistics with bootstrap 95 % limits (one axis, %); superseded version in neutral grey
    fig = go.Figure()
    for v, color in (("v1", C_GREY), ("v2", C_NONAF)):
        r = res if v == ver else other
        if not r:
            continue
        g, ci = r["summary"]["MIT-BIH"]["af_gross"], r["summary"]["MIT-BIH"]["af_gross_ci95"]
        y = [g[k] * 100 for k, _ in AF_KEYS]
        fig.add_trace(go.Bar(name=VERSIONS[v]["label"], x=[nm for _, nm in AF_KEYS], y=y, marker_color=color,
                             error_y=dict(type="data", array=[(ci[k][1] - g[k]) * 100 for k, _ in AF_KEYS],
                                          arrayminus=[(g[k] - ci[k][0]) * 100 for k, _ in AF_KEYS],
                                          color=C_TEXT2, thickness=1),
                             customdata=[[ci[k][0] * 100, ci[k][1] * 100] for k, _ in AF_KEYS],
                             hovertemplate="95 % limits %{customdata[0]:.1f}–%{customdata[1]:.1f}<br>" +"%{x}<br>%{y:.1f} %<extra>" + v + "</extra>"))
    fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.08, height=360, plot_bgcolor="white",
                      title="AF detection on MIT-BIH (gross, record-level bootstrap 95 % limits)",
                      yaxis=dict(range=[0, 108], title="%", gridcolor=GRID), legend=dict(orientation="h", y=-0.15),
                      margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, width="stretch")

    t1, t2, t3, t4 = st.tabs(["AF per record", "Beats per record", "NST (noise)", "Paced records"])
    rows = [r for r in res["records"] if r["db"] == "mitdb" and not r.get("paced")]
    with t1:
        only = st.checkbox("Only records with reference or device AF", value=True)
        st.dataframe(pd.DataFrame([{
            "record": r["rec"], "ref episodes": r["af"]["ref_episodes"], "device episodes": r["af"]["test_episodes"],
            "false episodes": r["af"]["FP"], "missed episodes": r["af"]["FN"],
            "ESe %": _p(r["af"]["ep_se"]), "E+P %": _p(r["af"]["ep_ppv"]), "DSe %": _p(r["af"]["dur_se"]),
            "D+P %": _p(r["af"]["dur_ppv"]), "ref AF (s)": round(r["af"]["ref_af_s"]),
            "device AF (s)": round(r["af"]["test_af_s"])} for r in rows
            if not only or r["af"]["ref_af_s"] > 0 or r["af"]["test_af_s"] > 0]), hide_index=True,
            width="stretch")
    with t2:
        if "beat_class" in rows[0]:
            st.dataframe(pd.DataFrame([{
                "record": r["rec"], "QRS Se %": _p(r["qrs_se"]), "QRS +P %": _p(r["qrs_ppv"]),
                "ref V": r["beat_class"]["n_ref_V"], "VEB Se %": _p(r["beat_class"]["veb_se"]),
                "VEB +P %": _p(r["beat_class"]["veb_ppv"]), "ref S": r["beat_class"]["n_ref_S"],
                "SVEB Se %": _p(r["beat_class"]["sveb_se"]), "SVEB +P %": _p(r["beat_class"]["sveb_ppv"]),
                "HR RMS err (bpm)": round(r["hr_rms_bpm"], 2)} for r in rows]), hide_index=True,
                width="stretch")
        else:
            st.info("v1 outputs no beat classes. Switch to v2.")
    with t3:
        st.dataframe(pd.DataFrame([{
            "record": r["rec"], "QRS Se %": _p(r["qrs_se"]), "QRS +P %": _p(r["qrs_ppv"]),
            "HR RMS err (bpm)": round(r["hr_rms_bpm"], 2), "HR windows missing": r.get("hr_device_missing"),
            "device AF episodes (all false)": r["af"]["test_episodes"],
            **({"VEB Se %": _p(r["beat_class"]["veb_se"]), "VEB +P %": _p(r["beat_class"]["veb_ppv"])}
               if "beat_class" in r else {})} for r in res["records"] if r["db"] == "nstdb"]),
            hide_index=True, width="stretch")
        st.caption("NST records are MIT-BIH 118 / 119 with electrode-motion noise at 24 … −6 dB SNR; they contain no "
                   "AF, so any device AF is false.")
    with t4:
        st.dataframe(pd.DataFrame([{"record": r["rec"], "QRS Se %": _p(r["qrs_se"]), "QRS +P %": _p(r["qrs_ppv"]),
                                    "ref AF (s)": round(r["af"]["ref_af_s"]),
                                    "device AF (s)": round(r["af"]["test_af_s"])}
                                   for r in res["records"] if r.get("paced")]), hide_index=True,
                     width="stretch")
        st.caption("EC57 3.1.2: reported per record, excluded from every aggregate. Not intended for paced patients.")
    with st.expander("Full generated EC57 report"):
        st.markdown(load_text(VERSIONS[ver]["report"]))


def view_record(ver, res):
    recs = res["records"]

    def lab(r):
        tags = (["AF"] if r["af"]["ref_af_s"] > 0 else []) + (["false AF"] if r["af"]["FP"] else []) + \
               (["paced"] if r.get("paced") else [])
        return f"{r['db']}/{r['rec']}" + (f"  ·  {', '.join(tags)}" if tags else "")
    default = next((k for k, r in enumerate(recs) if r["rec"] == "222"), 0)
    k = st.selectbox("Record", range(len(recs)), index=default, format_func=lambda k: lab(recs[k]))
    r = recs[k]
    db, rec = r["db"], r["rec"]
    ref = reference(db, rec)
    dev = device(VERSIONS[ver]["ann"], db, rec)
    fs, n = ref["fs"], ref["n"]
    start = int(E.LEARNING_S * fs)

    cols = st.columns(6)
    cols[0].metric("AF episodes ref / device", f"{r['af']['ref_episodes']} / {r['af']['test_episodes']}")
    cols[1].metric("False / missed episodes", f"{r['af']['FP']} / {r['af']['FN']}")
    cols[2].metric("AF duration Se", pct(r["af"]["dur_se"]))
    cols[3].metric("AF duration +P", pct(r["af"]["dur_ppv"]))
    cols[4].metric("QRS Se · +P (%)", f"{r['qrs_se'] * 100:.1f} · {r['qrs_ppv'] * 100:.1f}")
    if "beat_class" in r:
        b = r["beat_class"]
        f1 = lambda v: "–" if v is None or not np.isfinite(v) else f"{v * 100:.1f}"
        cols[5].metric("VEB Se · +P (%)", f"{f1(b['veb_se'])} · {f1(b['veb_ppv'])}", f"{b['n_ref_V']} reference V",
                       delta_color="off", delta_arrow="off")

    # whole-record timeline: reference rhythm, device AF, ectopic beats (reference vs device)
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.04)
    seen = set()
    for a, s0, s1 in segments(ref["rh_s"], ref["rh_aux"], n):
        nm = a.strip("(") or "?"
        col = C_AF if a == "(AFIB" else C_AFL if a == "(AFL" else C_GREY if a == "?" else C_NONAF
        fig.add_trace(go.Bar(x=[(s1 - s0) / fs / 60], base=[s0 / fs / 60], y=["reference"], orientation="h",
                             marker=dict(color=col, line=dict(color="white", width=1)), name=f"reference {nm}",
                             showlegend=False, hovertemplate=f"reference {nm}<br>%{{base:.1f}}–{s1 / fs / 60:.1f} "
                                                             "min<extra></extra>"), row=1, col=1)
    for a, s0, s1 in segments(dev["rh_s"], dev["rh_aux"], n):
        nm = "AF" if a == "(AFIB" else "non-AF"
        fig.add_trace(go.Bar(x=[(s1 - s0) / fs / 60], base=[s0 / fs / 60], y=["device"], orientation="h",
                             marker=dict(color=C_AF if nm == "AF" else C_NONAF, line=dict(color="white", width=1)),
                             name=nm, legendgroup=nm, showlegend=nm not in seen,
                             hovertemplate=f"device {nm}<br>%{{base:.1f}}–{s1 / fs / 60:.1f} min<extra></extra>"),
                      row=2, col=1)
        seen.add(nm)
    ref_cls = E.aami_classes(ref["sym"])
    dcls = E.aami_classes(dev["sym"])
    for row, beats, cls, who in ((3, ref["beats"], ref_cls, "reference"), (4, dev["beats"], dcls, "device")):
        for c in ("S", "V"):
            m = cls == c
            fig.add_trace(go.Scatter(x=beats[m] / fs / 60, y=[c] * int(m.sum()), mode="markers",
                                     marker=dict(symbol="line-ns-open", size=10, color=CLASS_COLOR[c]),
                                     name=f"{c} beats", legendgroup=f"cls{c}",
                                     showlegend=bool(m.any()) and f"cls{c}" not in seen,
                                     hovertemplate=f"{who} {c} beat at %{{x:.2f}} min<extra></extra>"),
                          row=row, col=1)
            if m.any():
                seen.add(f"cls{c}")
    fig.add_vrect(x0=0, x1=E.LEARNING_S / 60, fillcolor="rgba(0,0,0,0.06)", line_width=0)
    for row, title in ((3, "ref ectopy"), (4, "device ectopy")):
        fig.update_yaxes(title_text=title, row=row, col=1, categoryorder="array", categoryarray=["S", "V"])
    fig.update_layout(height=430, barmode="overlay", plot_bgcolor="white", margin=dict(l=10, r=10, t=10, b=10),
                      legend=dict(orientation="h", y=-0.12), xaxis4=dict(title="minutes", gridcolor=GRID))
    st.plotly_chart(fig, width="stretch")
    st.caption("Row 1: reference rhythm (orange AF, yellow flutter, blue other, grey unlabelled). Row 2: device AF "
               "decision. Rows 3–4: every supraventricular (S) and ventricular (V) beat in the reference and in the "
               "device output. Grey band = 5-min learning period (not scored).")

    # ECG strip with reference vs device beat classes
    st.subheader("ECG with beat classes")
    events = [("start of test period", start / fs)]
    events += [(f"false AF episode {mmss(a)}–{mmss(b)}", a) for a, b in r["af"]["false_af_episodes"]]
    events += [(f"missed AF episode {mmss(a)}–{mmss(b)}", a) for a, b in r["af"]["missed_episodes"]]
    pi = pair(ref["beats"], dev["beats"], int(round(E.MATCH_S * fs)))
    miscls = [(ref["beats"][j], ref_cls[j], dcls[pi[j]]) for j in range(len(pi))
              if pi[j] >= 0 and ref_cls[j] in ("V", "S", "N") and ref_cls[j] != dcls[pi[j]] and ref["beats"][j] >= start]
    for c_ref, c_dev in (("V", "N"), ("N", "V"), ("S", "N"), ("N", "S")):
        hits = [bb for bb, ca, cd in miscls if ca == c_ref and cd == c_dev]
        if hits:
            events.append((f"first reference {c_ref} called {c_dev} ({len(hits)} in record)", max(0.0, hits[0] / fs - 5)))
    c1, c2, c3 = st.columns([3, 3, 1])
    ev = c1.selectbox("Jump to", range(len(events)), format_func=lambda j: events[j][0])
    span = c3.selectbox("Span", [10, 20, 30, 60], index=1, format_func=lambda s: f"{s} s")
    tmax = max(0.0, n / fs - span)
    t0 = c2.slider("Start (s)", 0.0, tmax, float(min(events[ev][1], tmax)), 1.0, key=f"t0_{ver}_{db}_{rec}_{ev}")
    a, b = int(t0 * fs), int(min(n, (t0 + span) * fs))
    x = signal(db, rec, a, b)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.arange(a, b) / fs, y=x, mode="lines", line=dict(color=C_INK, width=1),
                             name="ECG (first lead)", hovertemplate="%{x:.2f} s · %{y:.2f} mV<extra></extra>"))
    top, bot = (float(np.max(x)), float(np.min(x))) if len(x) else (1.0, -1.0)
    rng = max(0.5, top - bot)
    rm = (ref["beats"] >= a) & (ref["beats"] < b)
    dm = (dev["beats"] >= a) & (dev["beats"] < b)
    sym = np.array(ref["sym"])
    for c in ("N", "S", "V", "F", "Q"):
        mr = rm & (ref_cls == c)
        if mr.any():
            fig.add_trace(go.Scatter(x=ref["beats"][mr] / fs, y=[top + 0.18 * rng] * int(mr.sum()),
                                     mode="markers+text", text=list(sym[mr]), textposition="top center",
                                     textfont=dict(color=C_INK, size=11),
                                     marker=dict(symbol="triangle-down", size=9, color=CLASS_COLOR[c],
                                                 line=dict(color="white", width=1)),
                                     name=f"reference {c}", hovertemplate=f"reference {c} (%{{text}})<extra></extra>"))
        md = dm & (dcls == c)
        if md.any():
            fig.add_trace(go.Scatter(x=dev["beats"][md] / fs, y=[bot - 0.18 * rng] * int(md.sum()),
                                     mode="markers+text", text=[c] * int(md.sum()), textposition="bottom center",
                                     textfont=dict(color=C_INK, size=11),
                                     marker=dict(symbol="triangle-up", size=9, color=CLASS_COLOR[c],
                                                 line=dict(color="white", width=1)),
                                     name=f"device {c}", hovertemplate=f"device {c}<extra></extra>"))
    bad = [(bb / fs, f"reference {ca} · device {cd}") for bb, ca, cd in miscls if a <= bb < b]
    missed = [ref["beats"][j] / fs for j in np.flatnonzero(rm) if pi[j] < 0]
    if bad:
        fig.add_trace(go.Scatter(x=[v[0] for v in bad], y=[bot - 0.42 * rng] * len(bad), mode="markers",
                                 marker=dict(symbol="x", size=11, color=C_INK), name="class disagreement",
                                 text=[v[1] for v in bad], hovertemplate="%{text}<extra></extra>"))
    if missed:
        fig.add_trace(go.Scatter(x=missed, y=[bot - 0.42 * rng] * len(missed), mode="markers",
                                 marker=dict(symbol="circle-open", size=11, color=C_INK, line=dict(width=2)),
                                 name="missed beat", hovertemplate="missed reference beat<extra></extra>"))
    for lab_, s0, s1 in segments(ref["rh_s"], ref["rh_aux"], n):
        if s1 > a and s0 < b and lab_ in ("(AFIB", "(AFL"):
            fig.add_vrect(x0=max(a, s0) / fs, x1=min(b, s1) / fs, fillcolor="rgba(244,114,48,0.10)", line_width=0)
    for s0, s1 in [(p * fs, q * fs) for p, q in r["af"]["false_af_episodes"]]:
        if s1 > a and s0 < b:
            fig.add_vrect(x0=max(a, s0) / fs, x1=min(b, s1) / fs, line=dict(color=C_AF, width=1, dash="dot"),
                          fillcolor="rgba(0,0,0,0)")
    fig.update_layout(height=430, plot_bgcolor="white", margin=dict(l=10, r=10, t=10, b=10),
                      legend=dict(orientation="h", y=-0.2), uirevision=f"{db}/{rec}/{a}/{b}",
                      xaxis=dict(title="time (s)", gridcolor=GRID, range=[a / fs, b / fs]),
                      yaxis=dict(title="mV", gridcolor=GRID, range=[bot - 0.6 * rng, top + 0.45 * rng]))
    st.plotly_chart(fig, width="stretch")
    st.caption("Above the ECG: reference beat labels (MIT-BIH symbols, marker colour = AAMI class N / S / V). Below: "
               "the device's class for every detected beat. ✕ = class disagreement, ○ = reference beat the device "
               "missed. Light orange = reference AF / flutter; dotted orange outline = false device AF episode.")


def view_beatclass(res):
    bc = load_json("results/beatclass/model.json")
    if not bc:
        st.info("No beat classifier trained (results/beatclass/model.json missing).")
        return
    st.markdown("**N / S / V beat classifier** (AAMI classes; bundle-branch-block beats count as N). Trained on "
                f"{', '.join(bc['training_databases'])} only: {len(bc['training_subjects'])} subjects, "
                + ", ".join(f"{v:,} {k}" for k, v in bc["training_beats"].items())
                + f" beats. Decision thresholds V ≥ {bc['thresholds']['V']:.2f}, S ≥ {bc['thresholds']['S']:.2f}.")
    c1 = c2 = st.container()
    with c1:
        st.subheader("Cross-validation (patient-grouped, nested)")
        st.dataframe(pd.DataFrame([{"database": db, **{f"{c} {m}": round(s_[c][k] * 100, 1) for c in ("N", "S", "V")
                                                         for m, k in (("Se %", "se"), ("+P %", "ppv"))}}
                                   for db, s_ in bc["cv_nested"].items()]), hide_index=True, width="stretch")
        st.caption("N beats were sub-sampled per record for training, so CV +P for S / V is optimistic.")
    s = res["summary"]["MIT-BIH"] if "beat_gross" in res["summary"]["MIT-BIH"] else None
    with c2:
        st.subheader("EC57 test: MIT-BIH (44 records)")
        if s:
            g, a, ci = s["beat_gross"], s["beat_average"], s["beat_gross_ci95"]
            st.dataframe(pd.DataFrame([{"statistic": nm, "gross %": round(g[k] * 100, 2),
                                        "95 % limits": f"{ci[k][0] * 100:.1f}–{ci[k][1] * 100:.1f}",
                                        "average %": round(a[k] * 100, 2)}
                                       for k, nm in (("veb_se", "VEB Se"), ("veb_ppv", "VEB +P"),
                                                     ("veb_fpr", "VEB FPR"), ("sveb_se", "SVEB Se"),
                                                     ("sveb_ppv", "SVEB +P"), ("sveb_fpr", "SVEB FPR"))]),
                         hide_index=True, width="stretch")
        else:
            st.info("Select v2: v1 outputs no beat classes.")
    if not s:
        return
    rows = [r for r in res["records"] if r["db"] == "mitdb" and not r.get("paced")]
    m = np.sum([np.asarray(r["beat_class"]["matrix"]) for r in rows], axis=0)
    st.subheader("Beat-by-beat matrix (EC57 Table 3, summed over the 44 records)")
    mat = pd.DataFrame(m, index=[f"reference {x}" for x in "NSVFQOX"], columns=[f"device {x}" for x in "nsvfqox"])
    st.dataframe(mat.iloc[:5, [0, 1, 2, 5]], width="stretch")
    st.caption("Rows: reference class; columns: device class; 'device o' = reference beat the device missed. The "
               "device outputs only n / s / v.")
    st.subheader("Runs (EC57 4.4, gross)")
    st.dataframe(pd.DataFrame([
        {"runs": kind, "couplet Se %": _p(x["couplet_se"]), "couplet +P %": _p(x["couplet_ppv"]),
         "short Se %": _p(x["short_se"]), "short +P %": _p(x["short_ppv"]), "long Se %": _p(x["long_se"]),
         "long +P %": _p(x["long_ppv"])} for kind, x in (("ventricular", s["runs_v_gross"]),
                                                          ("supraventricular", s["runs_s_gross"]))]),
        hide_index=True, width="stretch")
    st.info("SVEB results are reported for information. The recommendation is not to claim SVEB detection; S classes "
            "are used inside the AF detector. LBBB / RBBB are not separate classes (no LBBB and only 3 RBBB records "
            "in the training databases).")


def view_firmware(ver, res):
    spec = load_json(VERSIONS[ver]["model"])
    st.subheader("Frozen device")
    if spec:
        items = {"model": spec["name"], "model sha256": spec["model_sha256"],
                 "beat detector sha256": spec["beatdet_sha256"],
                 "AF training databases": ", ".join(spec["training_databases"])
                 + f" ({len(spec['training_subjects'])} records)",
                 "operating point": json.dumps(spec["operating_point"])}
        if spec.get("beatclass_models"):
            items["beat classifier"] = ", ".join(f"{k}: {v['sha256'][:16]}…" for k, v in spec["beatclass_models"].items())
            items["beat classifier training"] = ", ".join(spec["beatclass_training_databases"])
        st.dataframe(pd.DataFrame(items.items(), columns=["item", "value"]), hide_index=True, width="stretch")
    dc = load_json("results/ec57/device_correlation.json")
    st.subheader("Firmware C vs evaluated algorithm (EC57 3.3)")
    if dc:
        c = st.columns(4)
        c[0].metric("Records", len(dc["records"]))
        c[1].metric("Bit-identical features", f"{dc['records_bit_identical_features']} / {len(dc['records'])}")
        c[2].metric("AF decision flips", f"{dc['total_decision_flips']} / {dc['total_windows']}")
        c[3].metric("Max |Δp|", f"{dc['max_abs_prob_diff']:.1e}")
        st.caption(f"Model checked: `{dc['model']}` (host compiler: {dc['host']}). "
                   + ("This is the v1 device: the v2 beat classifier and its 9 window features are not yet in C, so "
                      "v2 still needs this test. " if ver == "v2" else "") + "Not yet run on the ESP32.")
        st.dataframe(pd.DataFrame(dc["records"]), hide_index=True, width="stretch", height=250)
    else:
        st.info("Run scripts/ec57_device_correlation.py.")
    st.subheader("Submission package (EC57 Annex A reports)")
    sub = ROOT / "docs" / "regulatory" / "submission"
    files = sorted(p for p in sub.glob("*") if p.is_file()) if sub.exists() else []
    if files:
        pdf = [p for p in files if p.suffix == ".pdf"]
        for p in pdf:
            st.download_button(f"⬇ {p.name}", p.read_bytes(), file_name=p.name, mime="application/pdf",
                               key=f"dl_{p.name}", type="primary")
        st.caption("Line-format reports in the layouts of EC57 Annex A (bxb / rxr / epicmp style), as text and CSV:")
        cols = st.columns(3)
        for j, p in enumerate(f for f in files if f.suffix != ".pdf"):
            cols[j % 3].download_button(p.name, p.read_bytes(), file_name=p.name, key=f"dl_{p.name}")
        if (sub / "README.md").exists():
            with st.expander("What each file is"):
                st.markdown((sub / "README.md").read_text())
    else:
        st.info("Not generated yet: run scripts/ec57_submission_report.py.")
    for title, rel in (("EC57 disclosures", "docs/regulatory/EC57_DISCLOSURES.md"),
                       ("Regulatory gaps (what is still missing for FDA)", "docs/regulatory/REGULATORY_GAPS.md")):
        with st.expander(title):
            st.markdown(load_text(rel))


def render():
    with st.sidebar:
        st.header("EC57 evaluation")
        avail = [v for v in VERSIONS if (ROOT / VERSIONS[v]["results"]).exists()]
        if not avail:
            st.error("No EC57 results. Run scripts/train_ec57.py / train_ec57_v2.py.")
            st.stop()
        ver = st.radio("Device version", avail, format_func=lambda v: VERSIONS[v]["label"], key="ec57_ver")
        st.caption("Read from the frozen results; nothing is recomputed. MIT-BIH and NST were never used for "
                   "training.")
    st.title("Atrial fibrillation detection: ANSI/AAMI EC57 evaluation")
    res = load_json(VERSIONS[ver]["results"])
    other = load_json(VERSIONS["v1" if ver == "v2" else "v2"]["results"])
    if ver == "v2":
        st.warning("v2 was designed after the v1 results on this test set were seen (all changes developed on "
                   "training data only). Both versions are kept and disclosed.", icon="ℹ️")
    views = ["EC57 summary", "Record viewer", "Beat classifier", "Firmware & documents"]
    view = st.segmented_control("EC57 view", views, default=views[0], key="ec57_view",
                                label_visibility="collapsed") or views[0]
    if view == views[0]:
        view_summary(ver, res, other)
    elif view == views[1]:
        view_record(ver, res)
    elif view == views[2]:
        view_beatclass(res)
    else:
        view_firmware(ver, res)
    st.caption("Data: MIT-BIH Arrhythmia and Noise Stress Test databases (PhysioNet). Research use only, not a "
               "medical device.")
