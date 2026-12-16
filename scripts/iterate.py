"""Iteration on development CV only: multi-scale context features for Model A.

Selection uses the CV accuracy on development subjects; held-out test numbers are recorded but never used to choose.
Usage: PYTHONPATH=src python scripts/iterate.py
"""
import json
import logging
import pickle
from pathlib import Path

import numpy as np

from afib_detect.experiment import _jsonable, _strip
from afib_detect.features import FEATURE_NAMES, add_context
from afib_detect.pipeline import FeatureStore, load_config, run_gbm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
cfg = load_config("config.yaml")
splits = json.loads(Path("results/splits.json").read_text())
out_p = Path("results/iterations.json")
out = json.loads(out_p.read_text()) if out_p.exists() else {}


def recontext(fs_, det, W, ks):
    nb = len(FEATURE_NAMES) + (2 if det == "osea" else 0)
    for m in fs_.recs:
        z = m["z"]
        for key in list(z):
            if key.endswith(f"_{det}_w{W}") or key == f"w{W}_X_{det}":
                base = z[key][:, :nb]
                z[key] = np.hstack([base] + [add_context(base, k)[:, nb:] for k in ks])


for det in ("osea", "xqrs"):
    for W in (30, 10):
        for ks in ([1, 3], [1, 3, 10]):
            for aug in (False, True):
                name = f"A_{det}{'_aug' if aug else ''}_w{W}_ctx{'-'.join(map(str, ks))}"
                if name in out:
                    continue
                fs_ = FeatureStore(cfg)
                recontext(fs_, det, W, ks)
                r = run_gbm(cfg, fs_, splits, W, det, aug=aug)
                out[name] = _strip(r)
                logging.info("%s CV %.4f +- %.4f | test %.4f", name, r["cv_acc_mean"], r["cv_acc_std"],
                             r["test_clean"]["accuracy"])
                r["model"].booster_.save_model(f"models/{name}.txt")
                with open(f"models/{name}_preds.pkl", "wb") as f:
                    pickle.dump({k: r.get(k) for k in ("oof", "test_pred", "test_noisy_pred", "final_tune")}, f)
                out_p.write_text(json.dumps(_jsonable(out), indent=1))
