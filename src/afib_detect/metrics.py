"""Window-level classification metrics (sklearn)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score


def binary_metrics(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> dict:
    y = np.asarray(y).astype(int)
    yhat = (np.asarray(p) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    se = tp / (tp + fn) if tp + fn else np.nan
    sp = tn / (tn + fp) if tn + fp else np.nan
    ppv = tp / (tp + fp) if tp + fp else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    try:
        auc = roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan
    except ValueError:
        auc = np.nan
    return dict(n=int(len(y)), accuracy=(tp + tn) / len(y), sensitivity=se, specificity=sp, ppv=ppv, f1=f1,
                auroc=auc, tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), threshold=float(thr))


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold maximising accuracy (used on validation / out-of-fold predictions only)."""
    grid = np.linspace(0.05, 0.95, 91)
    acc = [np.mean((p >= t) == y) for t in grid]
    return float(grid[int(np.argmax(acc))])


def smooth_probs(p: np.ndarray, rec_ids: np.ndarray, starts: np.ndarray, k: int) -> np.ndarray:
    """Median-filter probabilities over +-k consecutive windows of the same record."""
    if k <= 0:
        return p
    out = p.copy()
    for r in np.unique(rec_ids):
        idx = np.where(rec_ids == r)[0]
        idx = idx[np.argsort(starts[idx])]
        q = p[idx]
        sm = np.array([np.median(q[max(0, i - k):i + k + 1]) for i in range(len(q))])
        out[idx] = sm
    return out
