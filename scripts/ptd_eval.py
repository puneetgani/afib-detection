"""Evaluate our beat detector/classifier (ptd) against the reference annotations, next to OSEA.

QRS detection: Se / PPV with a 150 ms window, pooled over records (first 5 s skipped, EC57 convention).
R-peak placement: median and IQR of (detected - reference) in ms for matched beats.
Beat classes (mitdb only, AAMI grouping of the reference): V sensitivity / PPV, share of N beats called N,
and the share of all beats left unknown (Q).

Usage: PYTHONPATH=src python scripts/ptd_eval.py [--split train|test|all] [--osea] [--noise]
Tune on --split train only; --split test is for the final report.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from afib_detect import data as D
from afib_detect.beatdet import ptd_detect, set_params
from afib_detect.inference import FS, _noise, all_patients, data_root, record_annotations
from afib_detect.pipeline import noisy_signal

AAMI_V = {"V", "E"}
AAMI_N = {"N", "L", "R", "e", "j"}


def match(ref, det, tol):
    """Greedy one-to-one matching of sorted index arrays within tol samples -> (ref_idx, det_idx) pairs."""
    pairs = []
    used = np.zeros(len(det), bool)
    for i, r in enumerate(ref):
        lo = np.searchsorted(det, r - tol)
        best, bd = -1, tol + 1
        for k in range(lo, min(len(det), lo + 4)):
            if not used[k] and abs(det[k] - r) < bd:
                best, bd = k, abs(det[k] - r)
        if best >= 0:
            used[best] = True
            pairs.append((i, best))
    return pairs


def eval_record(args):
    db, rec, det, cond = args[:4]
    if len(args) > 4 and args[4]:
        set_params(**args[4])
    r = D.load_record(db, rec, data_root(), FS)
    x = r.signal if cond is None else noisy_signal(r.signal, _noise(), db, rec, cond[0], cond[1], FS)
    if det == "ptd":
        q, t = ptd_detect(x, FS)
    else:
        from afib_detect.osea import cached_osea, osea_detect, refine_peaks
        if cond is None:
            q, t = cached_osea(f"{db}_{rec}", r.signal, FS, data_root())
        else:
            q, t = osea_detect(x, FS); q = refine_peaks(x, q, FS)
        o = np.argsort(q); q, t = q[o], t[o]
    ann = record_annotations(db, rec)
    ref, sym = np.asarray(ann["beat_s"]), np.asarray(ann["beat_sym"])
    start = int(5 * FS)
    keep_r, keep_d = ref >= start, q >= start
    ref, sym, q, t = ref[keep_r], sym[keep_r], q[keep_d], t[keep_d]
    pairs = match(ref, q, int(0.15 * FS))
    ri = np.array([p[0] for p in pairs], int); di = np.array([p[1] for p in pairs], int)
    out = dict(db=db, rec=rec, tp=len(pairs), fn=len(ref) - len(pairs), fp=len(q) - len(pairs),
               off=((q[di] - ref[ri]) / FS * 1000).tolist() if len(pairs) else [],
               n_det=len(q), n_q=int(np.sum(t == 13)))
    if db == "mitdb" and len(pairs):
        rs, dt = sym[ri], t[di]
        isv, isn = np.isin(rs, list(AAMI_V)), np.isin(rs, list(AAMI_N))
        out.update(v_ref=int(isv.sum()), v_tp=int((isv & (dt == 5)).sum()), v_det=int((dt == 5).sum()),
                   n_ref=int(isn.sum()), n_tp=int((isn & (dt == 1)).sum()))
    return out


def summarise(rows, label):
    tp, fn, fp = (sum(r[k] for r in rows) for k in ("tp", "fn", "fp"))
    off = np.concatenate([np.asarray(r["off"]) for r in rows if r["off"]])
    m = [r for r in rows if "v_ref" in r]
    vref, vtp, vdet = (sum(r[k] for r in m) for k in ("v_ref", "v_tp", "v_det"))
    nref, ntp = sum(r["n_ref"] for r in m), sum(r["n_tp"] for r in m)
    s = dict(label=label, records=len(rows), se=tp / (tp + fn), ppv=tp / (tp + fp), f1=2 * tp / (2 * tp + fn + fp),
             fn=fn, fp=fp, off_med_ms=float(np.median(off)),
             off_iqr_ms=float(np.subtract(*np.percentile(off, [75, 25]))),
             v_se=vtp / vref if vref else None, v_ppv=vtp / vdet if vdet else None,
             n_as_n=ntp / nref if nref else None,
             unknown_frac=sum(r["n_q"] for r in rows) / max(1, sum(r["n_det"] for r in rows)))
    print(f"{label:>18}: Se {s['se']*100:6.2f}  PPV {s['ppv']*100:6.2f}  F1 {s['f1']*100:6.2f} (FN {fn}, FP {fp}) | "
          f"R off {s['off_med_ms']:+.1f} ms IQR {s['off_iqr_ms']:.1f} | "
          f"V Se {100*(s['v_se'] or 0):5.1f} PPV {100*(s['v_ppv'] or 0):5.1f} | N->N {100*(s['n_as_n'] or 0):5.1f} | "
          f"Q {100*s['unknown_frac']:4.1f} %", flush=True)
    return s


def worst(rows, n=6):
    rs = sorted(rows, key=lambda r: (r["fn"] + r["fp"]) / max(1, r["tp"] + r["fn"]), reverse=True)[:n]
    print("    worst: " + ", ".join(f"{r['db']}/{r['rec']} FN {r['fn']} FP {r['fp']}" for r in rs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "test", "all"])
    ap.add_argument("--osea", action="store_true")
    ap.add_argument("--noise", action="store_true", help="also em/ma/bw at 12, 6, 0 dB")
    ap.add_argument("--out")
    ap.add_argument("--params", default="{}", help='JSON, e.g. {"th_frac": 0.3}')
    a = ap.parse_args()
    params = json.loads(a.params)
    recs = [(p["db"], p["rec"]) for p in all_patients() if a.split == "all" or p["split"] == a.split]
    conds = [None] + ([(t, s) for t in ("em", "ma", "bw") for s in (12, 6, 0)] if a.noise else [])
    from afib_detect.beatdet import build
    build()                                   # once, before the workers start
    dets = ["ptd"] + (["osea"] if a.osea else [])
    res = {}
    with ProcessPoolExecutor(8) as ex:
        for cond in conds:
            for det in dets:
                rows = list(ex.map(eval_record, [(db, rec, det, cond, params if det == 'ptd' else None) for db, rec in recs]))
                lab = f"{det} {'clean' if cond is None else f'{cond[0]} {cond[1]}dB'}"
                res[lab] = summarise(rows, lab)
                if cond is None:
                    worst(rows)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
