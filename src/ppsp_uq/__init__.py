"""Uncertainty-aware multi-view prediction from mobile sensing (EMA) and clinical data.

Reference implementation for:
    Xu et al. "Incorporating Uncertainty in Predictive Models Using Mobile Sensing and
    Clinical Data: A Case Study on Persistent Post-Surgical Pain." Proc. ACM IMWUT 9(2), 2025.
    https://doi.org/10.1145/3729488
"""

from .evaluation import cross_val_predict_early_fusion, cross_val_predict_multiview
from .fusion import alpha_to_opinion, dempster_combine, dempster_combine_pair
from .metrics import evaluate, metrics_at_sensitivity, referral_curve, uncertainty_threshold_curve
from .model import Prediction, UncertaintyAwareClassifier
from .preprocessing import MultiViewPreprocessor, ema_statistics
from .synthetic import SyntheticCohort, make_synthetic_cohort

__version__ = "0.1.0"

__all__ = [
    "UncertaintyAwareClassifier",
    "Prediction",
    "MultiViewPreprocessor",
    "ema_statistics",
    "make_synthetic_cohort",
    "SyntheticCohort",
    "dempster_combine",
    "dempster_combine_pair",
    "alpha_to_opinion",
    "evaluate",
    "metrics_at_sensitivity",
    "uncertainty_threshold_curve",
    "referral_curve",
    "cross_val_predict_multiview",
    "cross_val_predict_early_fusion",
]
