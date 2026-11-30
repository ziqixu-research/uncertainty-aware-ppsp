"""Evaluation metrics from Section 5 of the paper."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
    roc_curve,
)

__all__ = ["metrics_at_sensitivity", "evaluate", "uncertainty_threshold_curve", "referral_curve"]


def metrics_at_sensitivity(y_true, y_score, target: float = 0.85) -> dict:
    """Precision / specificity / F1 / NPV at the first threshold reaching ``target`` sensitivity."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    fpr, tpr, thr = roc_curve(y_true, y_score)
    i = int(np.argmax(tpr >= target))
    pred = (y_score >= thr[i]).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    prec = tp / max(tp + fp, 1)
    sens = tp / max(tp + fn, 1)
    return {
        "threshold": float(thr[i]),
        "sensitivity": sens,
        "specificity": tn / max(tn + fp, 1),
        "precision": prec,
        "npv": tn / max(tn + fn, 1),
        "f1": 2 * prec * sens / max(prec + sens, 1e-12),
    }


def evaluate(y_true, y_score, sensitivity: float = 0.85) -> dict:
    """AUROC, AUPRC, Brier, log loss and operating-point metrics at fixed sensitivity."""
    y_true = np.asarray(y_true)
    y_score = np.clip(np.asarray(y_score, dtype=float), 1e-7, 1 - 1e-7)
    out = {
        "auroc": roc_auc_score(y_true, y_score),
        "auprc": average_precision_score(y_true, y_score),
        "brier": brier_score_loss(y_true, y_score),
        "log_loss": log_loss(y_true, y_score),
    }
    out.update({f"{k}@sens{sensitivity:.2f}": v
                for k, v in metrics_at_sensitivity(y_true, y_score, sensitivity).items()
                if k != "threshold"})
    return out


def uncertainty_threshold_curve(y_true, y_score, uncertainty, thresholds=None, min_n: int = 10) -> pd.DataFrame:
    """AUROC / AUPRC on patients whose uncertainty is below each threshold (Fig. 2).

    Thresholds with fewer than ``min_n`` patients, or with only one class, are skipped.
    """
    y_true, y_score, u = map(np.asarray, (y_true, y_score, uncertainty))
    if thresholds is None:
        thresholds = np.quantile(u, np.linspace(0.05, 1.0, 20))
    rows = []
    for t in thresholds:
        m = u <= t
        if m.sum() < min_n or len(np.unique(y_true[m])) < 2:
            continue
        rows.append({
            "threshold": float(t),
            "n": int(m.sum()),
            "coverage": float(m.mean()),
            "auroc": roc_auc_score(y_true[m], y_score[m]),
            "auprc": average_precision_score(y_true[m], y_score[m]),
        })
    return pd.DataFrame(rows)


def referral_curve(y_true, y_score, uncertainty, coverages=np.linspace(0.2, 1.0, 9)) -> pd.DataFrame:
    """Keep the most-confident ``coverage`` fraction of patients and refer the rest.

    Returns AUROC on the retained patients for each coverage level, a common way to
    show that uncertainty can triage cases for clinician review.
    """
    y_true, y_score, u = map(np.asarray, (y_true, y_score, uncertainty))
    order = np.argsort(u)
    rows = []
    for c in coverages:
        keep = order[: max(2, int(round(c * len(u))))]
        if len(np.unique(y_true[keep])) < 2:
            continue
        rows.append({"coverage": float(c), "n": len(keep),
                     "auroc": roc_auc_score(y_true[keep], y_score[keep]),
                     "auprc": average_precision_score(y_true[keep], y_score[keep])})
    return pd.DataFrame(rows)
