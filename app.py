"""Streamlit viewer: AF models (OSEA-based best, or our own beat detector) on every patient (train / test).

Run:  .venv/bin/streamlit run app.py
Needs data/ (mitdb, afdb, nstdb from PhysioNet); the OSEA model also needs bash scripts/build_osea.sh.
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from afib_detect import data as D  # noqa: E402
from afib_detect.features import FEATURE_NAMES  # noqa: E402
from afib_detect.inference import (BEST_MODEL, FS, RHYTHM_NAMES, all_patients, app_models, condition_key,  # noqa: E402
                                   model_results,
                                   data_root, feature_names, load_booster, parse_model_name, predict_record,
                                   record_annotations, record_metrics, record_signal)
from afib_detect.metrics import binary_metrics  # noqa: E402
from afib_detect.osea import osea_binary  # noqa: E402

# ----------------------------------------------------------------------------- palette (role-based)
C_NONAF = "#257de0"   # categorical slot 1 (blue)   -> non-AF
C_AF = "#f47230"      # categorical slot 2 (orange) -> AF
C_AFL = "#f2a600"     # slot 4 (yellow)             -> atrial flutter (excluded from scoring)
C_UNK = "#bdbdbd"     # neutral                     -> unlabelled
C_INK = "#333333"
C_TEXT2 = "#666666"
GRID = "#eeeeee"
LAB_NAME = {D.AF: "AF", D.AFL: "Atrial flutter", D.OTHER: "Non-AF rhythm", D.UNKNOWN: "Unlabelled"}
LAB_COLOR = {D.AF: C_AF, D.AFL: C_AFL, D.OTHER: C_NONAF, D.UNKNOWN: C_UNK}
NOISE_NAMES = {"em": "Electrode motion (em)", "ma": "Muscle artifact (ma)", "bw": "Baseline wander (bw)"}
DB_NAMES = {"afdb": "MIT-BIH AF Database", "mitdb": "MIT-BIH Arrhythmia Database"}
HR = FEATURE_NAMES.index("hr")

st.set_page_config(page_title="AFib detection – test patients", layout="wide")


def missing_requirements() -> list[str]:
    root = data_root()
    miss = [f"PhysioNet `{db}` in `{root / db}`" for db in ("mitdb", "afdb", "nstdb")
            if not (root / db / "RECORDS").exists()]
    if osea_binary() is None and "_osea" in st.session_state.get("model", BEST_MODEL):
        miss.append("OSEA binary (`bash scripts/build_osea.sh`)")
    return miss


# ----------------------------------------------------------------------------- cached loaders
@st.cache_data(show_spinner=False, max_entries=64)
def get_pred(db, rec, model, noise):
    return predict_record(db, rec, model, noise)


@st.cache_data(show_spinner=False, max_entries=4)
def get_signal(db, rec, noise):
    return record_signal(db, rec, noise)[2]


@st.cache_data(show_spinner=False, max_entries=8)
def get_annotations(db, rec):
    return record_annotations(db, rec)


@st.cache_data(show_spinner=False)
def get_importance(model):
    spec = parse_model_name(model)
    return pd.Series(load_booster(model).feature_importance("gain"), index=feature_names(spec["det"], spec["ks"]))


def hms(sec: float) -> str:
    sec = int(round(sec))
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def outcomes(res, thr):
    pred = (res["p"] >= thr).astype(int)
    keep = res["keep"].astype(bool)
    y = res["y"].astype(int)
    out = np.full(len(pred), "not scored", dtype=object)
    out[keep & (pred == 1) & (y == 1)] = "TP"
    out[keep & (pred == 0) & (y == 0)] = "TN"
    out[keep & (pred == 1) & (y == 0)] = "FP"
    out[keep & (pred == 0) & (y == 1)] = "FN"
    return pred, out


def runs(values, starts, w):
    """Merge consecutive windows with the same value -> [(value, start_s, end_s)]."""
    out, i = [], 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[j + 1] == values[i]:
            j += 1
        out.append((values[i], starts[i] / FS, (starts[j] + w) / FS))
        i = j + 1
    return out


def pct(v, nd=1):
    return "n/a" if v is None or not np.isfinite(v) else f"{v * 100:.{nd}f} %"


# ----------------------------------------------------------------------------- figures
def band_traces(fig, row, segs, name_of, color_of, ylab, seen):
    """Horizontal bars per category on one band row (x in hours)."""
    cats: dict = {}
    for v, a, b in segs:
        cats.setdefault(v, []).append((a, b))
    for v, ab in cats.items():
        a = np.array([x[0] for x in ab]) / 3600
        b = np.array([x[1] for x in ab]) / 3600
        nm = name_of(v)
        fig.add_trace(go.Bar(
            y=[ylab] * len(a), x=b - a, base=a, orientation="h", marker_color=color_of(v), marker_line_width=0,
            name=nm, legendgroup=nm, showlegend=nm not in seen, width=0.8,
            customdata=np.c_[[hms(x * 3600) for x in a], [hms(x * 3600) for x in b]],
            hovertemplate=f"<b>{nm}</b><br>%{{customdata[0]}} – %{{customdata[1]}}<extra>{ylab}</extra>"),
            row=row, col=1)
        seen.add(nm)


def timeline_figure(res, thr):
    w = int(res["W"]) * FS
    st_ = res["starts"]
    t_mid = (st_ + w / 2) / FS / 3600
    pred, outc = outcomes(res, thr)
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.035,
                        row_heights=[0.08, 0.08, 0.54, 0.30],
                        subplot_titles=("", "", "Model output: P(AF), smoothed", "Heart rate (bpm)"))
    seen: set = set()
    segs = [(int(v), a / FS, b / FS) for v, a, b in zip(res["seg_lab"], res["seg_start"], res["seg_end"])]
    band_traces(fig, 1, segs, LAB_NAME.get, LAB_COLOR.get, "Reference", seen)
    band_traces(fig, 2, runs(list(pred), st_, w), lambda v: "AF" if v else "Non-AF rhythm",
                lambda v: C_AF if v else C_NONAF, "Model", seen)
    fig.add_trace(go.Scatter(
        x=t_mid, y=res["p"], mode="lines", line=dict(color=C_INK, width=2), name="P(AF)", showlegend=False,
        customdata=np.c_[[hms(s / FS) for s in st_], np.round(res["p_raw"], 3), outc],
        hovertemplate="%{customdata[0]}<br>P(AF) smoothed %{y:.3f}<br>raw %{customdata[1]}"
                      "<br>%{customdata[2]}<extra></extra>"), row=3, col=1)
    fig.add_hline(y=thr, line=dict(color=C_TEXT2, width=1, dash="dash"), row=3, col=1,
                  annotation_text=f"threshold {thr:.2f}", annotation_position="top left",
                  annotation_font_color=C_TEXT2)
    for lab, sym in (("FP", "x"), ("FN", "triangle-down")):
        m = outc == lab
        if m.any():
            fig.add_trace(go.Scatter(
                x=t_mid[m], y=res["p"][m], mode="markers", name=f"{lab} ({m.sum()})",
                marker=dict(symbol=sym, size=10, color=C_INK, line=dict(width=1.5, color="white")),
                hovertemplate=f"<b>{lab}</b> %{{x:.2f}} h<br>P(AF) %{{y:.3f}}<extra></extra>"), row=3, col=1)
    fig.add_trace(go.Scatter(x=t_mid, y=res["X"][:, HR], mode="lines", line=dict(color=C_INK, width=1.5),
                             showlegend=False, hovertemplate="%{x:.2f} h<br>%{y:.0f} bpm<extra></extra>"), row=4, col=1)
    fig.update_layout(height=640, barmode="overlay", margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="white",
                      legend=dict(orientation="h", y=1.08, x=0), hovermode="closest")
    fig.update_yaxes(range=[-0.02, 1.02], row=3, col=1)
    fig.update_yaxes(gridcolor=GRID)
    fig.update_xaxes(gridcolor=GRID)
    fig.update_xaxes(title_text="Time from record start (hours)", row=4, col=1)
    return fig


FEATURE_INFO = {  # label, description
    "n_beats": ("Beats", "Number of detected beats in the window"),
    "hr": ("Heart rate (bpm)", "60 / mean RR"),
    "mean_rr": ("Mean RR (s)", "Mean RR interval"),
    "median_rr": ("Median RR (s)", "Median RR interval"),
    "sdnn": ("SDNN (s)", "Standard deviation of RR intervals"),
    "rmssd": ("RMSSD (s)", "Root mean square of successive RR differences"),
    "rmssd_norm": ("nRMSSD", "RMSSD / mean RR"),
    "pnn20": ("pNN20", "Fraction of successive RR differences > 20 ms"),
    "pnn50": ("pNN50", "Fraction of successive RR differences > 50 ms"),
    "cov": ("CoV of RR", "SD / mean of RR"),
    "mad_drr_norm": ("Median |ΔRR| / RR", "Median absolute successive RR difference, normalised by mean RR"),
    "iqr_drr_norm": ("IQR ΔRR / RR", "Interquartile range of successive RR differences, normalised"),
    "frac_big_drr": ("Large ΔRR fraction", "Fraction of |ΔRR| / mean RR > 15 %"),
    "max_drr_norm": ("Max |ΔRR| / RR", "Largest successive RR change, normalised"),
    "sampen": ("Sample entropy", "SampEn of the RR series (m = 1, r = 30 ms)"),
    "cosen": ("COSEn", "Coefficient of sample entropy (SampEn − ln 2r − ln mean RR); AF is high"),
    "tpr": ("Turning-point ratio", "Turning points / expected for a random series (≈1 for random, AF)"),
    "shannon_ent": ("Shannon entropy", "Entropy of the normalised RR histogram (16 bins)"),
    "sd1": ("Poincaré SD1 (s)", "Short-term RR variability"),
    "sd2": ("Poincaré SD2 (s)", "Long-term RR variability"),
    "sd1_sd2": ("SD1 / SD2", "Poincaré shape; near 1 for AF's round cloud"),
    "p_coherence": ("P-wave coherence", "Power of the averaged P region / mean single-beat P power. "
                                        "Organised P waves average coherently (high); AF f-waves do not (low)"),
    "p_corr": ("P-wave correlation", "Mean correlation of each beat's P region with the average P region"),
    "qrs_corr": ("QRS correlation", "Mean correlation of each QRS (±60 ms) with the QRS template"),
    "frac_pvc": ("PVC fraction", "Fraction of beats the beat classifier labelled PVC"),
    "frac_unknown": ("Unclassified fraction", "Fraction of beats the beat classifier left unclassified (Q)"),
}
FEATURE_GROUPS = [
    ("Rate & RR", ["n_beats", "hr", "mean_rr", "median_rr", "sdnn"]),
    ("Irregularity", ["rmssd", "rmssd_norm", "pnn20", "pnn50", "cov", "mad_drr_norm", "iqr_drr_norm",
                      "frac_big_drr", "max_drr_norm"]),
    ("Entropy & complexity", ["sampen", "cosen", "tpr", "shannon_ent"]),
    ("Poincaré", ["sd1", "sd2", "sd1_sd2"]),
    ("P wave & morphology", ["p_coherence", "p_corr", "qrs_corr"]),
    ("Beat classes", ["frac_pvc", "frac_unknown"]),
]
PLAYER_HTML = (ROOT / "app_assets" / "ecg_player.html").read_text()


def _clean(v):
    v = float(v)
    return None if not np.isfinite(v) else round(v, 5)


def player_html(sig, res, ann, i, load_min, thr, res_model=BEST_MODEL):
    """Embed the canvas ECG player for a loaded segment around window i (30-s view, scroll + play)."""
    W = int(res["W"]); w = W * FS
    n = len(sig)
    half = int(load_min * 60 * FS / 2)
    c = int(res["starts"][i]) + w // 2
    a = max(0, min(c - half, n - 2 * half)); b = min(n, a + 2 * half)
    seg = np.clip(np.round(sig[a:b] * 1000), -32768, 32767).astype("<i2")
    bm = (res["beats"] >= a - FS) & (res["beats"] < b + FS)
    rs = np.asarray(ann["beat_s"]); rm = (rs >= a) & (rs < b)
    rh = [{"s": int(s), "aux": x, "name": RHYTHM_NAMES.get(x, x.strip("("))}
          for s, x in zip(ann["rhythm_s"], ann["rhythm_aux"])]
    keep_r = [k for k in range(len(rh)) if (k + 1 < len(rh) and rh[k + 1]["s"] > a) or k + 1 == len(rh)]
    rh = [rh[k] for k in keep_r if rh[k]["s"] < b]
    names = list(FEATURE_INFO)
    base = feature_names(parse_model_name(res_model).get("det", "osea"), [])  # base feature order in X
    col = {nm: base.index(nm) for nm in names}
    pred, outc = outcomes(res, thr)
    wins = []
    for j in np.where((res["starts"] + w > a) & (res["starts"] < b))[0]:
        wins.append({"i": int(j), "s": int(res["starts"][j]), "len": w, "y": int(res["y"][j]),
                     "keep": bool(res["keep"][j]), "frac": float(res["frac"][j]), "p": float(res["p"][j]),
                     "praw": float(res["p_raw"][j]), "pred": int(pred[j]), "out": str(outc[j]),
                     "f": {nm: _clean(res["X"][j, col[nm]]) for nm in names}})
    rr = np.diff(res["beats"][bm]) / FS
    lo, hi = (np.percentile(rr, [1, 99]) if len(rr) > 3 else (0.3, 1.5))
    data = {"fs": FS, "t0": int(a), "view_s": W, "view_start": int(res["starts"][i]),
            "sig_b64": base64.b64encode(seg.tobytes()).decode(),
            "beats": [int(x) for x in res["beats"][bm]], "btypes": [int(x) for x in res["types"][bm]],
            "ref_s": [int(x) for x in rs[rm]], "ref_sym": [ann["beat_sym"][k] for k in np.where(rm)[0]],
            "rhythm": rh, "windows": wins, "thr": float(thr),
            "rr_lo": float(max(0.0, np.floor(lo * 10) / 10 - 0.1)), "rr_hi": float(np.ceil(hi * 10) / 10 + 0.1),
            "groups": FEATURE_GROUPS, "label": {k: v[0] for k, v in FEATURE_INFO.items()},
            "desc": {k: v[1] for k, v in FEATURE_INFO.items()}}
    det_label = "our detector" if parse_model_name(res_model)["det"] == "ptd" else "OSEA"
    return PLAYER_HTML.replace("OSEA", det_label).replace("__DATA__", json.dumps(data))


def beat_template_figure(sig, res, i):
    """All beats of window i aligned on the R peak, with the P-wave and QRS regions the features use."""
    w = int(res["W"]) * FS
    s0 = int(res["starts"][i])
    q = res["beats"][(res["beats"] >= s0) & (res["beats"] < s0 + w)]
    pre, post = int(0.35 * FS), int(0.45 * FS)
    segs = np.array([sig[r - pre:r + post] for r in q if r - pre >= 0 and r + post <= len(sig)])
    t = (np.arange(-pre, post) / FS) * 1000
    fig = go.Figure()
    fig.add_vrect(x0=-250, x1=-80, fillcolor="rgba(106,76,226,0.13)", line_width=0, annotation_text="P-wave region",
                  annotation_position="top left", annotation_font_color=C_TEXT2)
    fig.add_vrect(x0=-60, x1=60, fillcolor="rgba(0,0,0,0.07)", line_width=0, annotation_text="QRS",
                  annotation_position="top left", annotation_font_color=C_TEXT2)
    for k, s in enumerate(segs):
        fig.add_trace(go.Scatter(x=t, y=s, mode="lines", line=dict(color="rgba(37,125,224,0.25)", width=1),
                                 showlegend=k == 0, name="individual beats", hoverinfo="skip"))
    if len(segs):
        fig.add_trace(go.Scatter(x=t, y=segs.mean(0), mode="lines", line=dict(color=C_INK, width=2.5),
                                 name="average beat", hovertemplate="%{x:.0f} ms<br>%{y:.2f} mV<extra></extra>"))
    fig.update_layout(height=330, plot_bgcolor="white", margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.12, x=0),
                      xaxis=dict(title="time relative to R peak (ms)", gridcolor=GRID, zeroline=False),
                      yaxis=dict(title="mV", gridcolor=GRID))
    return fig, len(segs)


# ----------------------------------------------------------------------------- page
MODES = ["Development models", "EC57 regulatory evaluation"]
with st.sidebar:
    mode = st.radio("Mode", MODES, key="mode",
                    help="Development models: the original inter-patient experiments (MIT-BIH used in training). "
                         "EC57: the frozen regulatory-track devices (v1, v2), tested on MIT-BIH / NST only.")
if mode == MODES[1]:
    import app_ec57  # noqa: E402
    if not (data_root() / "mitdb" / "RECORDS").exists():
        st.error("Missing PhysioNet `mitdb` / `nstdb` in data/. See README → Streamlit app.")
        st.stop()
    app_ec57.render()
    st.stop()

st.title("Atrial fibrillation detection: patient viewer")
miss = missing_requirements()
if miss:
    st.error("Missing: " + "; ".join(miss) + ". See README → Streamlit app.")
    st.stop()

models = app_models()
model = st.session_state.get("model", BEST_MODEL)
if model not in models:
    model = BEST_MODEL
spec = parse_model_name(model)
pub = model_results(model)
DET_NAME = "our beat detector (ptd)" if spec["det"] == "ptd" else "OSEA"
patients = {p["id"]: p for p in all_patients()}


def split_label(p: dict) -> str:
    return "TEST" if p["split"] == "test" else f"TRAIN · fold {p['fold']}" if p["split"] == "train" else "UNUSED"


with st.sidebar:
    st.header("Patient")
    show = st.radio("Show", ["All", "Test (held-out)", "Train"], horizontal=True)
    ids = [k for k, p in patients.items()
           if show == "All" or (show.startswith("Test") and p["split"] == "test")
           or (show == "Train" and p["split"] == "train")]
    default = next((k for k in ids if patients[k]["split"] == "test"), ids[0])
    pid = st.selectbox(f"Patient ({len(ids)})", ids, index=ids.index(default),
                       format_func=lambda k: f"{k} · {DB_NAMES[patients[k]['db']].replace('MIT-BIH ', '')} · "
                                             f"{split_label(patients[k])}")
    P = patients[pid]
    db, rec = P["db"], P["rec"]
    st.header("Signal condition")
    cond = st.radio("ECG", ["Clean", "With NSTDB noise"], horizontal=True)
    noise = None
    if cond != "Clean":
        nt = st.selectbox("Noise type", list(NOISE_NAMES), format_func=NOISE_NAMES.get)
        snr = st.select_slider("SNR (dB)", options=[24, 12, 6, 0], value=6)
        noise = (nt, snr)
        st.caption("Same noise segment and seed as the published stress test.")
    st.header("Model")
    st.selectbox("AF model", list(models), key="model", format_func=lambda m: models[m],
                 help="Both were selected by development-CV accuracy only; never tuned on the test patients.")
    st.markdown(f"**{model}**  \nLightGBM on RR/HRV + P-wave features from {DET_NAME} beats, {spec['W']}-s windows, "
                f"context ±{'/±'.join(map(str, spec['ks']))} windows. Selected by development-CV accuracy "
                f"({pub['cv_acc_mean'] * 100:.2f} % ± {pub['cv_acc_std'] * 100:.2f}). The final model was fit on "
                f"all {sum(p['split'] == 'train' for p in patients.values())} train patients.")
    thr_cv = round(float(pub["final_tune"]["thr"]), 4)
    with st.expander("What-if threshold"):
        thr = st.slider("Decision threshold", 0.01, 0.99, thr_cv, 0.01,
                        help=f"Default {thr_cv:.2f} was chosen on development CV folds only.")
        if abs(thr - thr_cv) > 1e-6:
            st.warning("Changed from the CV-tuned threshold: numbers are exploratory, not test results.")

cond_txt = "clean" if noise is None else f"{NOISE_NAMES[noise[0]]}, {noise[1]} dB"
hdr = st.columns([5, 2])
with hdr[0]:
    st.markdown(f"### {pid} &nbsp; <span style='font-size:0.8rem;padding:3px 10px;border-radius:12px;"
                f"background:{'#e6f4ea' if P['split'] == 'test' else '#fdeee6'};"
                f"color:{'#1e6b34' if P['split'] == 'test' else '#9a4317'}'>{split_label(P)}</span>",
                unsafe_allow_html=True)
    st.caption(f"{DB_NAMES[db]} · {cond_txt}")
if P["split"] == "train":
    st.warning("**Training patient.** The final model was fit on this patient's windows, so its results here are "
               "in-sample and optimistic. Use the TEST patients for an unbiased picture.", icon="⚠️")

with st.spinner(f"Running {model} on {pid} ({cond_txt}). The first run of a record takes up to a minute, "
                "then it is cached."):
    res = get_pred(db, rec, model, noise)
pred, outc = outcomes(res, thr)
mt = record_metrics(res, thr)
keep = res["keep"].astype(bool)

VIEWS = ["Patient timeline", "ECG player & features", "Summary: all patients"]
view = st.segmented_control("View", VIEWS, default=VIEWS[0], key="view", label_visibility="collapsed") or VIEWS[0]

# ----------------------------------------------------------------------------- view 1: patient timeline
if view == VIEWS[0]:
    true_burden = float(np.mean(res["y"][keep])) if keep.any() else np.nan
    pred_burden = float(np.mean(pred[keep])) if keep.any() else np.nan
    cols = st.columns(6)
    cols[0].metric("Recording", f"{int(res['n']) / FS / 3600:.1f} h", f"{len(keep)} windows", delta_color="off",
                   delta_arrow="off")
    cols[1].metric("Scored windows", f"{keep.sum()}", f"{(~keep).sum()} excluded", delta_color="off",
                   delta_arrow="off")
    cols[2].metric("Accuracy", pct(mt.get("accuracy", np.nan)))
    cols[3].metric("Sensitivity", pct(mt.get("sensitivity", np.nan)), help="n/a when the patient has no AF windows")
    cols[4].metric("Specificity", pct(mt.get("specificity", np.nan)), help="n/a when every window is AF")
    cols[5].metric("AF burden", pct(pred_burden), f"reference {pct(true_burden)}", delta_color="off",
                   delta_arrow="off")
    st.plotly_chart(timeline_figure(res, thr), use_container_width=True)
    st.caption(f"Reference = PhysioNet rhythm annotations. Model = window prediction after ±{int(res['k'])}-window "
               "median smoothing. Windows with atrial flutter, unlabelled signal or 0–50 % AF (transitions) are not "
               "scored. ✕ = false positive, ▼ = false negative.")
    c1, c2 = st.columns([1, 2])
    with c1:
        st.subheader("Confusion matrix")
        st.dataframe(pd.DataFrame([[mt.get("tn", 0), mt.get("fp", 0)], [mt.get("fn", 0), mt.get("tp", 0)]],
                                  index=["True non-AF", "True AF"], columns=["Pred non-AF", "Pred AF"]),
                     use_container_width=True)
    with c2:
        st.subheader("Misclassified windows")
        err = np.where(np.isin(outc, ["FP", "FN"]))[0]
        if len(err):
            st.dataframe(pd.DataFrame({
                "window": err, "start": [hms(res["starts"][i] / FS) for i in err], "error": outc[err],
                "P(AF)": np.round(res["p"][err], 3), "AF fraction": np.round(res["frac"][err], 2),
                "HR (bpm)": np.round(res["X"][err, HR], 0)}),
                hide_index=True, use_container_width=True, height=240)
            st.caption("Open the ECG player view and filter on FP / FN to inspect them.")
        else:
            st.success("No misclassified windows for this patient.")

# ----------------------------------------------------------------------------- view 2: ECG player
if view == VIEWS[1]:
    filt = st.radio("Start at", ["All windows", "False positives", "False negatives", "True AF", "True non-AF",
                                 "Not scored"], horizontal=True)
    sel = {"All windows": np.ones(len(outc), bool), "False positives": outc == "FP",
           "False negatives": outc == "FN", "True AF": keep & (res["y"] == 1),
           "True non-AF": keep & (res["y"] == 0), "Not scored": ~keep}[filt]
    idx = [int(j) for j in np.where(sel)[0]]
    if not idx:
        st.info("No windows in this group.")
    else:
        c1, c2 = st.columns([4, 1])
        i = c1.select_slider("Window", options=idx, value=idx[0],
                             format_func=lambda j: f"#{j} · {hms(res['starts'][j] / FS)}")
        rec_min = int(res["n"]) / FS / 60
        opts = [m for m in (10, 30, 60) if m < rec_min] + ([round(rec_min)] if rec_min <= 61 else [])
        load_min = c2.selectbox("Loaded segment", opts, index=min(1, len(opts) - 1),
                                format_func=lambda m: f"{m} min" if m < rec_min - 1 else f"whole record ({m} min)",
                                help="The player scrolls and plays through this much signal around the window.")
        with st.spinner("Loading ECG…"):
            sig = get_signal(db, rec, noise)
            ann = get_annotations(db, rec)
        components.html(player_html(sig, res, ann, i, load_min, thr, model), height=1010, scrolling=False)

        st.subheader(f"Window #{i}: every beat aligned on its R peak")
        cA, cB = st.columns([3, 2])
        fig, nb = beat_template_figure(sig, res, i)
        with cA:
            st.plotly_chart(fig, use_container_width=True)
        with cB:
            base = feature_names(spec["det"], [])
            xi = res["X"][i]
            for nm in ("p_coherence", "p_corr", "qrs_corr"):
                v = xi[base.index(nm)]
                st.metric(FEATURE_INFO[nm][0], "–" if not np.isfinite(v) else f"{v:.3f}", help=FEATURE_INFO[nm][1])
            st.caption(f"{nb} beats. In sinus rhythm the P waves line up and the average keeps a clear P wave; "
                       "in AF there is no consistent P wave, so the average in the purple region flattens.")

        st.subheader(f"All model features for window #{i}")
        imp = get_importance(model)
        names_all = list(imp.index)
        base = feature_names(spec["det"], [])
        X = pd.DataFrame(res["X"], columns=names_all)
        af_m, nf_m = keep & (res["y"] == 1), keep & (res["y"] == 0)
        rows = []
        for g, fs in FEATURE_GROUPS:
            for nm in fs:
                cols_nm = [nm] + [f"{nm}@ctx{k}" for k in spec["ks"]]
                rows.append({"group": g, "feature": FEATURE_INFO[nm][0], "this window": X.loc[i, nm],
                             **{f"median ±{k} windows": X.loc[i, f"{nm}@ctx{k}"] for k in spec["ks"]},
                             "patient mean, AF": X.loc[af_m, nm].mean() if af_m.any() else np.nan,
                             "patient mean, non-AF": X.loc[nf_m, nm].mean() if nf_m.any() else np.nan,
                             "model gain %": imp[cols_nm].sum() / imp.sum() * 100,
                             "definition": FEATURE_INFO[nm][1]})
        fdf = pd.DataFrame(rows)
        st.dataframe(fdf, hide_index=True, use_container_width=True, height=35 * (len(fdf) + 1) + 3,
                     column_config={c: st.column_config.NumberColumn(format="%.4g") for c in fdf.columns
                                    if c not in ("group", "feature", "definition")}
                     | {"model gain %": st.column_config.ProgressColumn(format="%.1f", min_value=0,
                                                                        max_value=float(fdf["model gain %"].max()))})
        st.caption(f"The model sees {len(names_all)} inputs: these {len(base)} features for the window itself plus "
                   f"their medians over ±{', ±'.join(map(str, spec['ks']))} neighbouring windows. "
                   "'model gain %' sums the LightGBM gain over all four versions of a feature.")

# ----------------------------------------------------------------------------- view 3: summary
if view == VIEWS[2]:
    which = st.radio("Patients", ["Test (held-out)", "Train (in-sample)"], horizontal=True)
    is_test = which.startswith("Test")
    group = [k for k, p in patients.items() if p["split"] == ("test" if is_test else "train")]
    if not is_test:
        st.warning("Train patients were used to fit the model: these numbers are in-sample and optimistic. "
                   "The published development-CV estimate (out-of-fold) is "
                   f"{pub['cv_acc_mean'] * 100:.2f} % ± {pub['cv_acc_std'] * 100:.2f}.", icon="⚠️")
    ckey = condition_key(noise)
    cdir = data_root() / "cache" / "app" / model
    todo = [s for s in group if not (cdir / f"{s.replace('/', '_')}_{ckey}.npz").exists()]
    st.markdown(f"Condition: **{cond_txt}**")
    run_all = not todo or st.button(f"Compute the remaining {len(todo)} of {len(group)} patients"
                                    + (" (takes a few minutes)" if len(todo) > 15 else ""))
    if not run_all:
        st.info(f"{len(group) - len(todo)}/{len(group)} patients computed for this condition.")
    else:
        rows, ys, ps = [], [], []
        bar = st.progress(0.0)
        for j, s in enumerate(group):
            d, r = patients[s]["db"], patients[s]["rec"]
            bar.progress(j / len(group), text=f"{s}…")
            rr = get_pred(d, r, model, noise)
            k = rr["keep"].astype(bool)
            m = record_metrics(rr, thr)
            ys.append(rr["y"][k]); ps.append(rr["p"][k])
            rows.append({"patient": s, "split": split_label(patients[s]), "database": DB_NAMES[d],
                         "hours": round(int(rr["n"]) / FS / 3600, 1), "scored windows": int(k.sum()),
                         "AF burden ref %": round(float(rr["y"][k].mean()) * 100, 1) if k.any() else None,
                         "AF burden model %": round(float((rr["p"][k] >= thr).mean()) * 100, 1) if k.any() else None,
                         "accuracy %": round(m["accuracy"] * 100, 2) if m.get("n") else None,
                         "sensitivity %": round(m["sensitivity"] * 100, 2) if np.isfinite(m.get("sensitivity", np.nan)) else None,
                         "specificity %": round(m["specificity"] * 100, 2) if np.isfinite(m.get("specificity", np.nan)) else None,
                         "FP": m.get("fp"), "FN": m.get("fn")})
        bar.empty()
        pm = binary_metrics(np.concatenate(ys).astype(int), np.concatenate(ps), thr)
        pubm = None
        if is_test:
            pubm = pub["test_clean"] if noise is None else pub["test_noisy"][f"{noise[0]}_{noise[1]}"]
        cols = st.columns(5)
        for c, key, nm in zip(cols, ["accuracy", "sensitivity", "specificity", "ppv", "auroc"],
                              ["Accuracy", "Sensitivity", "Specificity", "PPV", "AUROC"]):
            fmt = (lambda v: f"{v:.4f}") if key == "auroc" else (lambda v: pct(v, 2))
            c.metric(f"Pooled {nm}", fmt(pm[key]), f"published {fmt(pubm[key])}" if pubm else "in-sample",
                     delta_color="off", delta_arrow="off")
        st.caption(f"{pm['n']} scored windows pooled over {len(group)} {'test' if is_test else 'train'} patients "
                   f"(TN {pm['tn']}, FP {pm['fp']}, FN {pm['fn']}, TP {pm['tp']}).")
        df = pd.DataFrame(rows)
        st.dataframe(df, hide_index=True, use_container_width=True, height=min(35 * (len(df) + 1) + 3, 700))
        acc = df.dropna(subset=["accuracy %"]).sort_values("accuracy %")
        fig = go.Figure(go.Bar(x=acc["accuracy %"], y=acc["patient"], orientation="h", marker_color=C_NONAF,
                               text=acc["accuracy %"].map(lambda v: f"{v:.1f} %"), textposition="outside",
                               hovertemplate="%{y}<br>accuracy %{x:.2f} %<extra></extra>"))
        fig.update_layout(height=max(300, 22 * len(acc) + 80), margin=dict(l=10, r=40, t=40, b=10),
                          plot_bgcolor="white", title="Window accuracy per patient",
                          xaxis=dict(range=[min(50, acc["accuracy %"].min() - 5), 105], gridcolor=GRID,
                                     title="accuracy (%)"))
        st.plotly_chart(fig, use_container_width=True)

    if is_test:
        st.subheader("Published NSTDB noise stress test (14 test patients)")
        tn = pub["test_noisy"]
        snrs = [24, 12, 6, 0]
        fig = go.Figure()
        for col, nt in zip(["#257de0", "#f47230", "#00b894"], ["em", "ma", "bw"]):
            fig.add_trace(go.Scatter(x=[f"{s} dB" for s in snrs], y=[tn[f"{nt}_{s}"]["accuracy"] * 100 for s in snrs],
                                     mode="lines+markers", name=NOISE_NAMES[nt], line=dict(color=col, width=2),
                                     marker=dict(size=8),
                                     hovertemplate=f"{NOISE_NAMES[nt]}<br>%{{x}}: %{{y:.2f}} %<extra></extra>"))
        fig.add_hline(y=pub["test_clean"]["accuracy"] * 100, line=dict(color=C_TEXT2, dash="dash", width=1),
                      annotation_text=f"clean {pub['test_clean']['accuracy'] * 100:.2f} %",
                      annotation_position="bottom left")
        fig.update_layout(height=360, plot_bgcolor="white", margin=dict(l=10, r=10, t=30, b=10),
                          xaxis=dict(title="SNR", gridcolor=GRID), yaxis=dict(title="accuracy (%)", gridcolor=GRID),
                          legend=dict(orientation="h", y=1.14))
        st.plotly_chart(fig, use_container_width=True)
        with st.expander("Figures from the original evaluation (results/figures)"):
            figs = sorted((ROOT / "results" / "figures").glob("*.png"))
            cols = st.columns(2)
            for j, f in enumerate(figs):
                cols[j % 2].image(str(f), caption=f.stem)

st.caption("Data: MIT-BIH Arrhythmia, MIT-BIH Atrial Fibrillation and MIT-BIH Noise Stress Test databases "
           "(PhysioNet, ODC-By 1.0). Research use only, not a medical device.")
