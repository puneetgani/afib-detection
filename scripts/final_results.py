"""Assemble results/final_results.json: held-out test metrics (clean + NSTDB noise) for the CV-selected best GBM,
the CNN and the ensemble, plus reference-beat upper bound, window-level split, WFDB scoring and QRS comparison."""
import json
from pathlib import Path

s = json.loads(Path("results/summary.json").read_text())
M = s["metrics"]
best = s["best_deployable_model"]
ens = next((n for n in M if n.startswith("ENS_")), None)
keys = ["accuracy", "sensitivity", "specificity", "ppv", "f1", "auroc", "tn", "fp", "fn", "tp", "n", "threshold", "smooth_k"]
pick = lambda d: {k: d.get(k) for k in keys if k in d}
out = {"selection": "best deployable model by mean subject-grouped 5-fold CV accuracy on development subjects",
       "best_gbm": best, "cnn": "B_cnn_w10" if "B_cnn_w10" in M else None, "ensemble": ens,
       "best_reference_beat_model": s["best_reference_beat_model"], "models": {}}
for n in [x for x in (best, "B_cnn_w10", ens, s["best_reference_beat_model"]) if x]:
    m = M[n]
    out["models"][n] = {"cv_acc_mean": m["cv_acc_mean"], "cv_acc_std": m["cv_acc_std"], "cv_pooled": pick(m["cv_pooled"]),
                        "test_clean": pick(m["test_clean"]),
                        "test_noisy": {k: pick(v) for k, v in m.get("test_noisy", {}).items()}}
out["all_models_test_accuracy"] = {n: M[n]["test_clean"]["accuracy"] for n in M if not n.startswith("windowsplit")}
out["all_models_cv_accuracy_mean"] = {n: M[n]["cv_acc_mean"] for n in M if not n.startswith("windowsplit")}
out["window_level_split_OPTIMISTIC"] = {n: pick(M[n]) for n in M if n.startswith("windowsplit")}
out["wfdb_af_scoring"] = {n: {st: {k: v["aggregate"] for k, v in s["wfdb"][n][st].items() if k != "per_record"}
                              | {"epicmp_available": s["wfdb"][n]["epicmp_available"]} for st in ("cv", "test")}
                          for n in s["wfdb"]}
out["qrs_compare_annotations"] = s["qrs"]
out["test_subjects"] = s["splits"]["test"]
Path("results/final_results.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v["test_clean"].items()}
                  for k, v in out["models"].items()}, indent=0))
for k, v in out["models"].items():
    if v["test_noisy"]:
        for snr in (24, 12, 6, 0):
            rows = [x for kk, x in v["test_noisy"].items() if kk.endswith(f"_{snr}")]
            print(k, snr, " ".join(f"{mm}={sum(r[mm] for r in rows)/len(rows):.4f}" for mm in ("accuracy", "sensitivity", "specificity", "ppv", "f1", "auroc")))
