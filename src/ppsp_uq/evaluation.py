"""Cross-validation helpers: preprocessing is always fit inside each training fold."""

from __future__ import annotations

from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .model import UncertaintyAwareClassifier
from .preprocessing import MultiViewPreprocessor

__all__ = ["cross_val_predict_multiview", "cross_val_predict_early_fusion"]


def _subset(views: Mapping[str, pd.DataFrame], idx, names=None):
    names = names or list(views)
    return {k: views[k].iloc[idx] for k in names}


def cross_val_predict_multiview(
    views: Mapping[str, pd.DataFrame],
    y,
    model_factory: Callable[[], UncertaintyAwareClassifier] = UncertaintyAwareClassifier,
    view_names: Sequence[str] | None = None,
    n_splits: int = 10,
    random_state: int = 0,
    binary_views: Sequence[str] = ("diagnosis",),
) -> pd.DataFrame:
    """Out-of-fold fused probability and uncertainty, plus per-view uncertainty.

    Returns a DataFrame indexed like ``y`` with columns ``proba``, ``uncertainty``,
    ``fold`` and ``u_<view>`` for each view.
    """
    y = pd.Series(np.asarray(y), index=next(iter(views.values())).index)
    view_names = list(view_names or views)
    out = pd.DataFrame(index=y.index, columns=["proba", "uncertainty", "fold"], dtype=float)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for fold, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y)):
        prep = MultiViewPreprocessor(binary_views=[v for v in binary_views if v in view_names])
        Xtr = prep.fit_transform(_subset(views, tr, view_names), y.iloc[tr])
        Xte = prep.transform(_subset(views, te, view_names))
        model = model_factory().fit(Xtr, y.iloc[tr].values)
        pred = model.predict_full(Xte)
        rows = y.index[te]
        out.loc[rows, "proba"] = pred.proba[:, 1]
        out.loc[rows, "uncertainty"] = pred.uncertainty
        out.loc[rows, "fold"] = fold
        for v, u in pred.view_uncertainty.items():
            out.loc[rows, f"u_{v}"] = u
    return out


def cross_val_predict_early_fusion(
    views: Mapping[str, pd.DataFrame],
    y,
    estimator_factory: Callable,
    n_splits: int = 10,
    random_state: int = 0,
    binary_views: Sequence[str] = ("diagnosis",),
    oversample: bool = True,
) -> np.ndarray:
    """Baseline: same per-view preprocessing, then concatenate and fit one sklearn model."""
    y = pd.Series(np.asarray(y), index=next(iter(views.values())).index)
    proba = np.zeros(len(y))
    rng = np.random.default_rng(random_state)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for tr, te in skf.split(np.zeros(len(y)), y):
        prep = MultiViewPreprocessor(binary_views=binary_views)
        Xtr = np.hstack(list(prep.fit_transform(_subset(views, tr), y.iloc[tr]).values()))
        Xte = np.hstack(list(prep.transform(_subset(views, te)).values()))
        ytr = y.iloc[tr].values
        if oversample:
            pos, neg = np.where(ytr == 1)[0], np.where(ytr == 0)[0]
            minority, majority = (pos, neg) if len(pos) < len(neg) else (neg, pos)
            extra = rng.choice(minority, len(majority) - len(minority), replace=True)
            idx = np.r_[np.arange(len(ytr)), extra]
            Xtr, ytr = Xtr[idx], ytr[idx]
        proba[te] = estimator_factory().fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    return proba
