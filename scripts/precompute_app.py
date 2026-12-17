"""Precompute best-model predictions for the held-out test patients (used by app.py) and check that the pooled
test metrics reproduce results/iterations.json.

Usage: PYTHONPATH=src python scripts/precompute_app.py [--noise]   (--noise also runs every NSTDB type x SNR)
"""
import argparse
import json
import sys

import numpy as np

from afib_detect.inference import BEST_MODEL, ROOT, predict_record, test_subjects
from afib_detect.metrics import binary_metrics

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=BEST_MODEL)
ap.add_argument("--noise", action="store_true")
a = ap.parse_args()

conds = [None] + ([(t, s) for t in ("em", "ma", "bw") for s in (24, 12, 6, 0)] if a.noise else [])
recs = [tuple(s.split("/")) for s in test_subjects()]

for cond in conds:
    ys, ps, thr = [], [], None
    for db, rec in recs:
        r = predict_record(db, rec, a.model, cond)
        k = r["keep"].astype(bool)
        ys.append(r["y"][k]); ps.append(r["p"][k]); thr = float(r["thr"])
        print(f"{cond or 'clean'} {db}/{rec}: {k.sum()} windows, acc {np.mean((r['p'][k] >= thr) == r['y'][k]):.4f}",
              flush=True)
    m = binary_metrics(np.concatenate(ys).astype(int), np.concatenate(ps), thr)
    print(f"== {cond or 'clean'} pooled: " + ", ".join(f"{x}={m[x]:.4f}" for x in
                                                     ("accuracy", "sensitivity", "specificity", "auroc")))
    if cond is None:
        ref = json.loads((ROOT / "results" / "iterations.json").read_text()).get(a.model, {}).get("test_clean")
        if ref:
            print(f"   published: accuracy={ref['accuracy']:.4f} (n={ref['n']}), here n={m['n']}")
            if m["n"] != ref["n"]:
                sys.exit("MISMATCH: different number of scored test windows than published")
            if abs(ref["accuracy"] - m["accuracy"]) > 0.002:
                # Seen on macOS arm64 / wfdb 6.3 / scipy 1.17 / LightGBM 4.7: OSEA beats identical to
                # results/qrs_per_record.csv, but afdb/08219 (-16) and afdb/06426 (+3) AF windows differ.
                print(f"   WARNING: accuracy differs from published by {(m['accuracy'] - ref['accuracy']) * 100:+.2f} pp "
                      "(library/platform differences; compare per record with results/summary.json wfdb per_record)")
