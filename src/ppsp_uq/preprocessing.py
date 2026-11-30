"""Feature engineering used in the paper (Section 3).

* :func:`ema_statistics` turns raw, long-format EMA prompts into per-patient
  first- and higher-order statistics (mean, median, std, min, max, var, skew,
  kurtosis), plus compliance measures used in the uncertainty analysis.
* :class:`MultiViewPreprocessor` applies, **per view and fit on training data
  only**: imputation (mean for continuous views, 0 for binary diagnosis
  indicators), removal of one feature from each pair with |Pearson r| > 0.9,
  univariate selection (chi-square for binary, ANOVA F-test for continuous;
  keep p <= 0.2) and standardisation.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.feature_selection import chi2, f_classif
from sklearn.preprocessing import StandardScaler

__all__ = ["EMA_STATS", "ema_statistics", "MultiViewPreprocessor"]

EMA_STATS = ("mean", "median", "std", "min", "max", "var", "skew", "kurt")


def ema_statistics(
    ema: pd.DataFrame,
    items: Sequence[str],
    id_col: str = "patient_id",
    time_col: str = "timestamp",
    patients: Sequence | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarise long-format EMA into per-patient features.

    Parameters
    ----------
    ema
        One row per answered prompt, with ``id_col``, ``time_col`` and one column per item.
    items
        EMA item columns to summarise.
    patients
        Optional full list of patient ids; patients with no EMA get NaN rows, so the
        downstream preprocessor can mean-impute them (as in the paper).

    Returns
    -------
    features
        ``{item}_{stat}`` columns, indexed by patient id.
    compliance
        ``n_prompts``, ``n_days`` and ``prompts_per_day`` per patient.
    """
    g = ema.groupby(id_col)
    parts = []
    for item in items:
        s = g[item]
        stats = pd.DataFrame({
            f"{item}_mean": s.mean(),
            f"{item}_median": s.median(),
            f"{item}_std": s.std(),
            f"{item}_min": s.min(),
            f"{item}_max": s.max(),
            f"{item}_var": s.var(),
            f"{item}_skew": s.skew(),
            f"{item}_kurt": s.apply(lambda x: x.kurt()),
        })
        parts.append(stats)
    features = pd.concat(parts, axis=1)

    days = pd.to_datetime(ema[time_col]).dt.normalize()
    n_days = days.groupby(ema[id_col]).nunique()
    n_prompts = g.size()
    compliance = pd.DataFrame({
        "n_prompts": n_prompts,
        "n_days": n_days,
        "prompts_per_day": n_prompts / n_days,
    })

    if patients is not None:
        features = features.reindex(patients)
        compliance = compliance.reindex(patients)
    return features, compliance


class MultiViewPreprocessor:
    """Per-view imputation, de-correlation, univariate selection and scaling.

    Parameters
    ----------
    binary_views
        Names of views whose features are binary indicators (e.g. diagnoses).
        Missing values are set to 0 and features are tested with chi-square.
    p_threshold
        Keep features with univariate p-value <= this value (paper: 0.2).
    corr_threshold
        Drop one feature of every pair with |Pearson r| above this value (paper: 0.9).
    """

    def __init__(self, binary_views: Sequence[str] = ("diagnosis",), p_threshold: float = 0.2,
                 corr_threshold: float = 0.9):
        self.binary_views = tuple(binary_views)
        self.p_threshold = p_threshold
        self.corr_threshold = corr_threshold

    def _impute(self, name: str, df: pd.DataFrame) -> pd.DataFrame:
        if name in self.binary_views:
            return df.fillna(0.0)
        return df.fillna(self.means_[name])

    def fit(self, views: Mapping[str, pd.DataFrame], y) -> "MultiViewPreprocessor":
        y = np.asarray(y)
        self.means_, self.columns_, self.scalers_, self.pvalues_ = {}, {}, {}, {}
        for name, df in views.items():
            df = df.astype(float)
            self.means_[name] = df.mean()
            X = self._impute(name, df).fillna(0.0)  # all-NaN columns -> 0

            X = X.loc[:, X.std() > 0]
            corr = X.corr().abs()
            upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
            X = X.drop(columns=[c for c in upper.columns if (upper[c] > self.corr_threshold).any()])

            if name in self.binary_views:
                _, p = chi2(X.clip(lower=0).values, y)
            else:
                _, p = f_classif(X.values, y)
            p = pd.Series(np.nan_to_num(p, nan=1.0), index=X.columns)
            keep = p[p <= self.p_threshold].index.tolist() or [p.idxmin()]

            self.pvalues_[name] = p
            self.columns_[name] = keep
            self.scalers_[name] = StandardScaler().fit(X[keep].values)
        return self

    def transform(self, views: Mapping[str, pd.DataFrame]) -> dict[str, np.ndarray]:
        out = {}
        for name, cols in self.columns_.items():
            X = self._impute(name, views[name].astype(float))[cols].fillna(0.0)
            out[name] = self.scalers_[name].transform(X.values).astype(np.float32)
        return out

    def fit_transform(self, views: Mapping[str, pd.DataFrame], y) -> dict[str, np.ndarray]:
        return self.fit(views, y).transform(views)

    @property
    def n_features_(self) -> dict[str, int]:
        return {k: len(v) for k, v in self.columns_.items()}
