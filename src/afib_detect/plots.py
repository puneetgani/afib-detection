"""Aggregate plots: ROC, confusion matrix, accuracy vs SNR, QRS detection vs SNR."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from .metrics import smooth_probs


def make_plots(cfg, metrics, preds, best, out: Path, qrs_agg):
    out.mkdir(parents=True, exist_ok=True)
    main = [n for n in preds if n.startswith(("B_", "ENS_")) or n == best or n in ("A_ref_w30", "A_xqrs_aug_w30")]
    # ROC on held-out test (clean)
    plt.figure(figsize=(5.5, 5))
    for n in main:
        t = preds[n]["test_pred"]; tune = preds[n]["final_tune"]
        k = t["keep"].astype(bool)
        p = smooth_probs(t["p"], t["rid"], t["st"], tune["k"])[k]
        fpr, tpr, _ = roc_curve(t["y"][k], p)
        plt.plot(fpr, tpr, label=f"{n} (AUC {metrics[n]['test_clean']['auroc']:.3f})")
    plt.plot([0, 1], [0, 1], "k:", lw=0.8)
    plt.xlabel("1 - specificity"); plt.ylabel("sensitivity"); plt.title("ROC, held-out test subjects")
    plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(out / "roc_test.png", dpi=130); plt.close()
    # confusion matrix of best model
    t = metrics[best]["test_clean"]
    cm = np.array([[t["tn"], t["fp"]], [t["fn"], t["tp"]]])
    plt.figure(figsize=(4, 3.6))
    plt.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, f"{cm[i, j]}\n({cm[i, j] / cm[i].sum():.1%})", ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.xticks([0, 1], ["pred non-AF", "pred AF"]); plt.yticks([0, 1], ["non-AF", "AF"])
    plt.title(f"{best}\nheld-out test"); plt.tight_layout(); plt.savefig(out / "confusion_best.png", dpi=130); plt.close()
    # accuracy vs SNR
    snrs = cfg["noise"]["snrs_db"]; types = cfg["noise"]["types"]
    plt.figure(figsize=(6, 4.2))
    for n, m in metrics.items():
        if not m.get("test_noisy") or not (n.startswith(("B_", "ENS_")) or n == best or n in ("A_xqrs_aug_w30", "A_osea_w30")):
            continue
        acc = [np.mean([m["test_noisy"][f"{nt}_{x}"]["accuracy"] for nt in types]) for x in snrs]
        plt.plot(["clean"] + [f"{x}" for x in snrs], [m["test_clean"]["accuracy"]] + acc, "o-", label=n)
    plt.xlabel("SNR (dB), NSTDB noise (mean of em/ma/bw)"); plt.ylabel("accuracy"); plt.grid(alpha=0.3)
    plt.title("Accuracy vs noise, held-out test subjects"); plt.legend(fontsize=7); plt.tight_layout()
    plt.savefig(out / "accuracy_vs_snr.png", dpi=130); plt.close()
    # QRS detection vs SNR
    plt.figure(figsize=(6, 4))
    for det in ("xqrs", "osea"):
        se, pp = [], []
        for x in snrs:
            rows = [qrs_agg["noisy_test"][f"{det}/{nt}_{x}dB"] for nt in types]
            se.append(np.mean([r["sensitivity"] for r in rows])); pp.append(np.mean([r["ppv"] for r in rows]))
        plt.plot([str(x) for x in snrs], se, "o-", label=f"{det} Se")
        plt.plot([str(x) for x in snrs], pp, "s--", label=f"{det} +P")
    plt.xlabel("SNR (dB)"); plt.ylabel("vs reference beats"); plt.grid(alpha=0.3); plt.legend()
    plt.title("QRS detection under NSTDB noise (held-out test)"); plt.tight_layout()
    plt.savefig(out / "qrs_vs_snr.png", dpi=130); plt.close()
