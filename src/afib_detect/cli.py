"""Command line interface.

  python -m afib_detect.cli prepare  --config config.yaml   # beat detection + features (+ NSTDB noise) per record
  python -m afib_detect.cli gbm      --config config.yaml   # Model A: LightGBM, inter-patient CV + held-out test
  python -m afib_detect.cli cnn      --config config.yaml   # Model B: 1D ResNet
  python -m afib_detect.cli report   --config config.yaml   # ensemble, WFDB scoring (wrann/rdann, epicmp), plots, tables
  python -m afib_detect.cli all      --config config.yaml
"""
from __future__ import annotations

import argparse
import logging


def main(argv=None):
    ap = argparse.ArgumentParser(prog="afib_detect")
    ap.add_argument("stage", choices=["prepare", "gbm", "cnn", "report", "all"])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--data-dir", default=None, help="override data_dir (or set AFIB_DATA_DIR)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    from . import experiment
    from .pipeline import load_config
    cfg = load_config(a.config)
    if a.data_dir:
        cfg["data_dir"] = a.data_dir
    if a.stage in ("prepare", "all"):
        from .pipeline import prepare
        prepare(cfg, a.workers)
    if a.stage in ("gbm", "all"):
        experiment.stage_gbm(cfg)
    if a.stage in ("cnn", "all"):
        experiment.stage_cnn(cfg)
    if a.stage in ("report", "all"):
        experiment.stage_report(cfg)


if __name__ == "__main__":
    main()
