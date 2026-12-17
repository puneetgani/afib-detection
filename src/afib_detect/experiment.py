"""Experiment stages: Model A (LightGBM), Model B (CNN), ensemble, WFDB scoring, report."""
from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path

import numpy as np

from . import data as D
from .metrics import binary_metrics, smooth_probs
from .pipeline import (FeatureStore, cv_report, eval_preds, noisy_signal, run_gbm, window_level_split)
from .qrs import bandpass

log = logging.getLogger("afib")


def _dirs(cfg):
    res = Path(cfg["results_dir"]); res.mkdir(parents=True, exist_ok=True)
    mod = Path(cfg["models_dir"]); mod.mkdir(parents=True, exist_ok=True)
    return res, mod


def _strip(r):
    """Metrics-only view of a run result (JSON-serialisable)."""
    keep = ("cv_pooled", "cv_folds", "cv_acc_mean", "cv_acc_std", "final_tune", "test_clean", "test_noisy")
    return {k: r[k] for k in keep if k in r}


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_jsonable(v) for v in o.tolist()]
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        o = o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def stage_gbm(cfg):
    res_dir, mod_dir = _dirs(cfg)
    splits = json.loads((res_dir / "splits.json").read_text())
    fs_ = FeatureStore(cfg)
    out = {}
    for W in cfg["windows_s"]:
        for det in cfg["detectors"]:
            for aug in ([False, True] if det != "ref" else [False]):
                name = f"A_{det}{'_aug' if aug else ''}_w{W}"
                rj = res_dir / "runs" / f"{name}.json"
                if rj.exists() and (mod_dir / f"{name}_preds.pkl").exists():
                    out[name] = json.loads(rj.read_text())
                    continue
                log.info("running %s", name)
                r = run_gbm(cfg, fs_, splits, W, det, aug=aug)
                out[name] = _strip(r)
                log.info("%s CV acc %.4f +- %.4f | test acc %.4f", name, r["cv_acc_mean"], r["cv_acc_std"],
                         r["test_clean"]["accuracy"])
                r["model"].booster_.save_model(str(mod_dir / f"{name}.txt"))
                with open(mod_dir / f"{name}_preds.pkl", "wb") as f:
                    pickle.dump({k: r.get(k) for k in ("oof", "test_pred", "test_noisy_pred", "final_tune")}, f)
                rj.parent.mkdir(exist_ok=True)
                rj.write_text(json.dumps(_jsonable(out[name]), indent=1))
        for det in ("ref", "osea"):
            out[f"windowsplit_A_{det}_w{W}"] = window_level_split(cfg, fs_, W, det)
        (res_dir / "gbm_results_partial.json").write_text(json.dumps(_jsonable(out), indent=1))
    (res_dir / "gbm_results.json").write_text(json.dumps(_jsonable(out), indent=1))


# ----------------------------------------------------------------------------- CNN
def _record_windows(sig, starts, w):
    return np.stack([sig[s:s + w] for s in starts]).astype(np.float32)


def _cnn_arrays(cfg, fs_, subjects, W, noisy=None, noise=None):
    """Raw (band-passed) windows in the same order as FeatureStore.table(..., keep_only=False)."""
    root = D.data_root(cfg["data_dir"])
    fs = cfg["fs"]
    w = int(W * fs)
    Xs, ys, rid, st, kp = [], [], [], [], []
    for m in fs_.recs:
        if m["subject"] not in subjects:
            continue
        z = m["z"]
        r = D.load_record(m["db"], m["rec"], root, fs)
        x = r.signal
        if noisy is not None:
            x = noisy_signal(x, noise, m["db"], m["rec"], noisy[0], noisy[1], fs)
        sig = bandpass(x, fs)
        s = z[f"w{W}_starts"]
        Xs.append(_record_windows(sig, s, w)); ys.append(z[f"w{W}_y"]); kp.append(z[f"w{W}_keep"])
        rid += [f"{m['db']}/{m['rec']}"] * len(s); st.append(s)
    return np.vstack(Xs), np.concatenate(ys).astype(int), np.array(rid), np.concatenate(st), np.concatenate(kp)


def _subsample(keep, y, n, rng):
    idx = np.where(keep.astype(bool))[0]
    if len(idx) > n:
        # keep class balance roughly as in data but cap; oversample minority a bit
        pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
        npos = min(len(pos), n // 2)
        nneg = min(len(neg), n - npos)
        idx = np.concatenate([rng.choice(pos, npos, replace=False), rng.choice(neg, nneg, replace=False)])
    return idx


def stage_cnn(cfg):
    import torch
    from .cnn import predict_cnn, train_cnn
    from .noise import load_noise
    torch.set_num_threads(int(cfg["cnn"].get("threads", 4)))
    res_dir, mod_dir = _dirs(cfg)
    splits = json.loads((res_dir / "splits.json").read_text())
    fs_ = FeatureStore(cfg)
    c = cfg["cnn"]
    W = c["window_s"]
    root = D.data_root(cfg["data_dir"])
    noise = load_noise(root, cfg["fs"])
    rng = np.random.default_rng(cfg["seed"])
    folds = {int(k): set(v) for k, v in splits["folds"].items()}
    dev = set().union(*folds.values())
    test = set(splits["test"])
    Xd, yd, rd, sd, kd = _cnn_arrays(cfg, fs_, dev, W)
    subj_of = {f"{m['db']}/{m['rec']}": m["subject"] for m in fs_.recs}
    sub_d = np.array([subj_of[r] for r in rd])
    oof = {}
    for f, fsub in folds.items():
        tr = ~np.isin(sub_d, list(fsub))
        te = ~tr
        fold_pkl = mod_dir / f"B_cnn_fold{f}.pkl"
        if fold_pkl.exists():
            oof[f] = pickle.load(open(fold_pkl, "rb"))
            continue
        idx = np.where(tr)[0][_subsample(kd[tr], yd[tr], c.get("cv_max_train_windows", c["max_train_windows"]), rng)]
        log.info("CNN fold %d: training on %d windows", f, len(idx))
        model = train_cnn(Xd[idx], yd[idx], epochs=c["cv_epochs"], batch=c["batch"], lr=c["lr"], noise=noise,
                          p_noise=c["p_noise"], snrs=cfg["noise"]["snrs_db"], seed=cfg["seed"] + f, log=log.info)
        oof[f] = dict(p=predict_cnn(model, Xd[te]), y=yd[te], rid=rd[te], st=sd[te], keep=kd[te])
        pickle.dump(oof[f], open(fold_pkl, "wb"))
        log.info("CNN fold %d acc(0.5) %.4f", f, np.mean((oof[f]["p"][oof[f]["keep"]] >= .5) == oof[f]["y"][oof[f]["keep"]]))
    rep = cv_report(oof, cfg["smooth_k_grid"])
    idx = _subsample(kd, yd, c["max_train_windows"], rng)
    log.info("CNN final: training on %d windows", len(idx))
    model = train_cnn(Xd[idx], yd[idx], epochs=c["epochs"], batch=c["batch"], lr=c["lr"], noise=noise,
                      p_noise=c["p_noise"], snrs=cfg["noise"]["snrs_db"], seed=cfg["seed"], log=log.info)
    torch.save(model.state_dict(), mod_dir / "B_cnn_w10.pt")
    del Xd
    tune = rep["final_tune"]
    Xt, yt, rt, st_, kt = _cnn_arrays(cfg, fs_, test, W)
    pt = predict_cnn(model, Xt)
    rep["test_clean"] = eval_preds(pt, yt, rt, st_, kt, tune)
    rep["test_pred"] = dict(p=pt, y=yt, rid=rt, st=st_, keep=kt)
    rep["test_noisy"], rep["test_noisy_pred"] = {}, {}
    for nt in cfg["noise"]["types"]:
        for snr in cfg["noise"]["snrs_db"]:
            Xn, yn, rn, sn, kn = _cnn_arrays(cfg, fs_, test, W, noisy=(nt, snr), noise=noise)
            pn = predict_cnn(model, Xn)
            rep["test_noisy"][f"{nt}_{snr}"] = eval_preds(pn, yn, rn, sn, kn, tune)
            rep["test_noisy_pred"][f"{nt}_{snr}"] = dict(p=pn, y=yn, rid=rn, st=sn, keep=kn)
    log.info("CNN CV acc %.4f | test acc %.4f", rep["cv_acc_mean"], rep["test_clean"]["accuracy"])
    (res_dir / "cnn_results.json").write_text(json.dumps(_jsonable({"B_cnn_w10": _strip(rep)}), indent=1))
    with open(mod_dir / "B_cnn_w10_preds.pkl", "wb") as f:
        pickle.dump({k: rep.get(k) for k in ("oof", "test_pred", "test_noisy_pred", "final_tune")}, f)


# ----------------------------------------------------------------------------- report
def _load_preds(mod_dir, name):
    with open(mod_dir / f"{name}_preds.pkl", "rb") as f:
        return pickle.load(f)


def _ensemble(pa, pb, cfg):
    """Average probabilities of two models with identical window ordering."""
    def avg(a, b):
        assert np.array_equal(a["st"], b["st"]) and np.array_equal(a["rid"], b["rid"])
        d = dict(a); d["p"] = (a["p"] + b["p"]) / 2; return d
    oof = {f: avg(pa["oof"][f], pb["oof"][f]) for f in pa["oof"]}
    rep = cv_report(oof, cfg["smooth_k_grid"])
    tune = rep["final_tune"]
    t = avg(pa["test_pred"], pb["test_pred"])
    rep["test_clean"] = eval_preds(t["p"], t["y"], t["rid"], t["st"], t["keep"], tune)
    rep["test_pred"] = t
    rep["test_noisy"], rep["test_noisy_pred"] = {}, {}
    for k in pa["test_noisy_pred"]:
        n = avg(pa["test_noisy_pred"][k], pb["test_noisy_pred"][k])
        rep["test_noisy"][k] = eval_preds(n["p"], n["y"], n["rid"], n["st"], n["keep"], tune)
        rep["test_noisy_pred"][k] = n
    return rep


def _dur_s(s):
    parts = [float(x) for x in s.split(":")]
    v = 0.0
    for x in parts:
        v = v * 60 + x
    return v


def wfdb_rhythm_scoring(cfg, fs_, preds, model_name, out_root, W):
    """Write predicted rhythm annotations (wrann) per record and score them against .atr (rdann) + epicmp."""
    from .wfdb_eval import (aggregate_rhythm, find_epicmp, rhythm_compare, run_epicmp,
                            write_rhythm_annotation)
    root = D.data_root(cfg["data_dir"])
    meta = {f"{m['db']}/{m['rec']}": m for m in fs_.recs}
    epicmp = find_epicmp()
    fs = cfg["fs"]
    out = {}
    sets = {"cv": [(preds["oof"][f], preds["_fold_tunes"][i]) for i, f in enumerate(preds["oof"])],
            "test": [(preds["test_pred"], preds["final_tune"])]}
    for setname, items in sets.items():
        rows, ep_std, ep_full = [], [], []
        pdir = out_root / model_name / setname
        for o, tune in items:
            ps = smooth_probs(o["p"], o["rid"], o["st"], tune["k"])
            yhat = (ps >= tune["thr"]).astype(int)
            for rid in np.unique(o["rid"]):
                m = meta[rid]
                sel = o["rid"] == rid
                order = np.argsort(o["st"][sel])
                st_orig = np.round(o["st"][sel][order] * m["fs_orig"] / fs).astype(int)
                write_rhythm_annotation(pdir, m["rec"], m["fs_orig"], m["n_orig"], st_orig,
                                        int(W * m["fs_orig"]), yhat[sel][order])
                rc = rhythm_compare(str(root / m["db"] / m["rec"]), str(pdir / m["rec"]), n=m["n_orig"],
                                    fs=m["fs_orig"])
                rc.update(record=rid)
                rows.append(rc)
                if epicmp:
                    for lst, full in ((ep_std, False), (ep_full, True)):
                        e = run_epicmp(epicmp, root / m["db"], m["rec"], pdir, from_start=full)
                        if e:
                            e["record"] = rid
                            lst.append(e)
        agg = aggregate_rhythm(rows)
        res = {"python": {"aggregate": agg, "per_record": rows}}
        for key, lst in (("epicmp_ec57", ep_std), ("epicmp_from_start", ep_full)):
            if lst:
                ref = sum(_dur_s(e["ref_dur"]) for e in lst)
                tst = sum(_dur_s(e["test_dur"]) for e in lst)
                ov = sum(_dur_s(e["ref_dur"]) * (e["DSe"] / 100 if np.isfinite(e["DSe"]) else 0) for e in lst)
                res[key] = {"aggregate": dict(
                    ESe=sum(e["TPs"] for e in lst) / max(1, sum(e["TPs"] + e["FN"] for e in lst)),
                    EPP=sum(e["TPp"] for e in lst) / max(1, sum(e["TPp"] + e["FP"] for e in lst)),
                    DSe=ov / ref if ref else float("nan"), DPP=ov / tst if tst else float("nan")),
                    "per_record": lst}
        out[setname] = res
    out["epicmp_available"] = bool(epicmp)
    return out


def _qrs_tables(fs_, test_subjects):
    rows = [dict(r, subject=m["subject"], split="test" if m["subject"] in test_subjects else "cv")
            for m in fs_.recs for r in m["qrs"]]
    def agg(sel):
        tp = sum(r["tp"] for r in sel); fn = sum(r["fn"] for r in sel); fp = sum(r["fp"] for r in sel)
        return dict(n_records=len(sel), tp=tp, fn=fn, fp=fp, sensitivity=tp / max(1, tp + fn),
                    ppv=tp / max(1, tp + fp), f1=2 * tp / max(1, 2 * tp + fp + fn))
    out = {"clean": {}, "noisy_test": {}}
    for det in ("xqrs", "osea"):
        for db in ("mitdb", "afdb"):
            for split in ("cv", "test", "all"):
                sel = [r for r in rows if r["detector"] == det and r["condition"] == "clean" and r["db"] == db
                       and (split == "all" or r["split"] == split)]
                out["clean"][f"{det}/{db}/{split}"] = agg(sel)
        conds = sorted({r["condition"] for r in rows if r["condition"] != "clean"})
        for cnd in conds:
            out["noisy_test"][f"{det}/{cnd}"] = agg([r for r in rows if r["detector"] == det and r["condition"] == cnd])
    return out, rows


def stage_report(cfg):
    import csv
    from .plots import make_plots
    res_dir, mod_dir = _dirs(cfg)
    splits = json.loads((res_dir / "splits.json").read_text())
    fs_ = FeatureStore(cfg)
    metrics = json.loads((res_dir / "gbm_results.json").read_text())
    if (res_dir / "cnn_results.json").exists():
        metrics.update(json.loads((res_dir / "cnn_results.json").read_text()))
    if (res_dir / "iterations.json").exists():  # CV-driven iterations (scripts/iterate.py)
        metrics.update(json.loads((res_dir / "iterations.json").read_text()))
    names = [k for k in metrics if k.startswith(("A_", "B_"))]
    preds = {n: _load_preds(mod_dir, n) for n in names}
    # ensemble: best deployable Model A at 10 s (selected on CV accuracy only) + CNN
    cand = [n for n in names if n.startswith("A_") and "_ref" not in n and "_w10" in n]
    bestA10 = max(cand, key=lambda n: metrics[n]["cv_acc_mean"])
    if "B_cnn_w10" in preds:
        ens = _ensemble(preds[bestA10], preds["B_cnn_w10"], cfg)
        en = f"ENS_{bestA10}+B_cnn_w10"
        metrics[en] = _strip(ens)
        preds[en] = {k: ens.get(k) for k in ("oof", "test_pred", "test_noisy_pred", "final_tune")}
    deployable = [n for n in metrics if n.startswith(("A_", "B_", "ENS_")) and "A_ref" not in n]
    best = max(deployable, key=lambda n: metrics[n]["cv_acc_mean"])
    best_ref = max([n for n in metrics if n.startswith("A_ref")], key=lambda n: metrics[n]["cv_acc_mean"])
    log.info("best deployable by CV: %s; best with reference beats: %s", best, best_ref)
    # WFDB-based scoring for the main models
    wfdb_res = {}
    for n in dict.fromkeys([best, bestA10, "B_cnn_w10" if "B_cnn_w10" in preds else best, best_ref]):
        p = dict(preds[n])
        p["_fold_tunes"] = [{"k": m["smooth_k"], "thr": m["threshold"]} for m in metrics[n]["cv_folds"]]
        W = 30 if "_w30" in n else 10
        wfdb_res[n] = wfdb_rhythm_scoring(cfg, fs_, p, n, mod_dir / "wfdb_pred", W)
    qrs_agg, qrs_rows = _qrs_tables(fs_, set(splits["test"]))
    with open(res_dir / "qrs_per_record.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(qrs_rows[0].keys()))
        w.writeheader(); w.writerows(qrs_rows)
    summary = {"best_deployable_model": best, "best_reference_beat_model": best_ref, "ensemble_member_A": bestA10,
               "metrics": metrics, "wfdb": wfdb_res, "qrs": qrs_agg, "splits": splits}
    (res_dir / "summary.json").write_text(json.dumps(_jsonable(summary), indent=1))
    make_plots(cfg, metrics, preds, best, res_dir / "figures", qrs_agg)
    write_markdown(cfg, summary, res_dir / "results.md")


def _f(v, pct=True):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    return f"{100 * v:.2f}" if pct else f"{v:.3f}"


def write_markdown(cfg, s, path):
    M = s["metrics"]
    L = []
    L.append("### Inter-patient results (window level, kept windows)\n")
    L.append("CV = 5-fold subject-grouped CV on development subjects (mean ± sd of fold accuracy; other metrics pooled). "
             "Test = held-out subjects, never used for training or tuning.\n")
    L.append("| Model | CV acc | CV Se | CV Sp | CV F1 | Test acc | Test Se | Test Sp | Test PPV | Test F1 | Test AUROC | k | thr |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n, m in M.items():
        if not n.startswith(("A_", "B_", "ENS_")):
            continue
        cp, t = m["cv_pooled"], m["test_clean"]
        L.append(f"| {n} | {_f(m['cv_acc_mean'])} ± {_f(m['cv_acc_std'])} | {_f(cp['sensitivity'])} | {_f(cp['specificity'])} | "
                 f"{_f(cp['f1'])} | {_f(t['accuracy'])} | {_f(t['sensitivity'])} | {_f(t['specificity'])} | {_f(t['ppv'])} | "
                 f"{_f(t['f1'])} | {_f(t['auroc'], False)} | {t['smooth_k']} | {t['threshold']:.2f} |")
    L.append("\n### Held-out test confusion matrices (rows: true non-AF / AF)\n")
    L.append("| Model | TN | FP | FN | TP |")
    L.append("|---|---|---|---|---|")
    for n, m in M.items():
        if n.startswith(("A_", "B_", "ENS_")):
            t = m["test_clean"]
            L.append(f"| {n} | {t['tn']} | {t['fp']} | {t['fn']} | {t['tp']} |")
    L.append("\n### NSTDB noise stress test (held-out test subjects; accuracy %, mean of em/ma/bw; per-type in summary.json)\n")
    snrs = cfg["noise"]["snrs_db"]
    L.append("| Model | clean | " + " | ".join(f"{x} dB" for x in snrs) + " | Se @0 dB | Sp @0 dB |")
    L.append("|---|---|" + "---|" * len(snrs) + "---|---|")
    for n, m in M.items():
        if m.get("test_noisy"):
            acc = [np.mean([m["test_noisy"][f"{nt}_{x}"]["accuracy"] for nt in cfg["noise"]["types"]]) for x in snrs]
            se0 = np.mean([m["test_noisy"][f"{nt}_{snrs[-1]}"]["sensitivity"] for nt in cfg["noise"]["types"]])
            sp0 = np.mean([m["test_noisy"][f"{nt}_{snrs[-1]}"]["specificity"] for nt in cfg["noise"]["types"]])
            L.append(f"| {n} | {_f(m['test_clean']['accuracy'])} | " + " | ".join(_f(a) for a in acc) + f" | {_f(se0)} | {_f(sp0)} |")
    L.append("\n### Random window-level split (OPTIMISTIC, windows of the same patient in train and test — for comparison only)\n")
    L.append("| Model | acc | Se | Sp | F1 | AUROC |")
    L.append("|---|---|---|---|---|---|")
    for n, m in M.items():
        if n.startswith("windowsplit"):
            L.append(f"| {n} | {_f(m['accuracy'])} | {_f(m['sensitivity'])} | {_f(m['specificity'])} | {_f(m['f1'])} | {_f(m['auroc'], False)} |")
    L.append("\n### WFDB-based AF scoring (predicted rhythm written with wfdb.wrann, compared with .atr via wfdb.rdann; EC57-style)\n")
    L.append("Duration Se/+P and episode Se/+P in %, time accuracy over all annotated time (whole records, transitions and AFL included).\n")
    L.append("| Model | Set | Python DSe | Python D+P | Python ESe | Python E+P | Time acc | epicmp DSe | epicmp D+P | epicmp ESe | epicmp E+P |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for n, w in s["wfdb"].items():
        for st in ("cv", "test"):
            a = w[st]["python"]["aggregate"]
            e = w[st].get("epicmp_ec57", {}).get("aggregate", {})
            L.append(f"| {n} | {st} | {_f(a['dur_se'])} | {_f(a['dur_ppv'])} | {_f(a['ep_se'])} | {_f(a['ep_ppv'])} | {_f(a['accuracy'])} | "
                     f"{_f(e.get('DSe'))} | {_f(e.get('DPP'))} | {_f(e.get('ESe'))} | {_f(e.get('EPP'))} |")
    L.append("\nepicmp columns use the EC57 default (comparison starts 5 min into each record); the -f 0 (whole-record) run is in summary.json.\n")
    L.append("\n### QRS detection vs reference beats (wfdb.processing.compare_annotations, 150 ms window)\n")
    L.append("mitdb reference = cardiologist-audited .atr beats; afdb reference = .qrsc (manually corrected, 2 records) else the "
             "unaudited automatic .qrs annotations, so afdb numbers partly measure agreement with another detector.\n")
    L.append("| Detector | DB | Split | Records | Se | +P | F1 |")
    L.append("|---|---|---|---|---|---|---|")
    for k, a in s["qrs"]["clean"].items():
        d, db, sp = k.split("/")
        L.append(f"| {d} | {db} | {sp} | {a['n_records']} | {_f(a['sensitivity'])} | {_f(a['ppv'])} | {_f(a['f1'])} |")
    L.append("\nNoisy held-out test records:\n")
    L.append("| Detector | Noise | Se | +P | F1 |")
    L.append("|---|---|---|---|---|")
    for k, a in s["qrs"]["noisy_test"].items():
        d, cnd = k.split("/")
        L.append(f"| {d} | {cnd} | {_f(a['sensitivity'])} | {_f(a['ppv'])} | {_f(a['f1'])} |")
    path.write_text("\n".join(L) + "\n")
