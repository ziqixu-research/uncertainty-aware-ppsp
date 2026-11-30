import numpy as np
import pandas as pd
import pytest
import torch

from ppsp_uq import (
    MultiViewPreprocessor,
    UncertaintyAwareClassifier,
    ema_statistics,
    evaluate,
    make_synthetic_cohort,
    uncertainty_threshold_curve,
)
from ppsp_uq.evidential import edl_digamma_loss, kl_to_uniform_dirichlet


@pytest.fixture(scope="module")
def cohort():
    return make_synthetic_cohort(n_patients=300, random_state=1)


def test_kl_is_zero_for_uniform_and_positive_otherwise():
    assert kl_to_uniform_dirichlet(torch.ones(1, 2)).abs().item() < 1e-6
    assert kl_to_uniform_dirichlet(torch.tensor([[5.0, 1.0]])).item() > 0


def test_edl_loss_prefers_evidence_for_true_class():
    y = torch.tensor([1])
    good = edl_digamma_loss(torch.tensor([[1.0, 10.0]]), y, epoch=10)
    bad = edl_digamma_loss(torch.tensor([[10.0, 1.0]]), y, epoch=10)
    assert good.item() < bad.item()


def test_ema_statistics_shapes_and_compliance():
    ema = pd.DataFrame({
        "patient_id": ["a", "a", "a", "b"],
        "timestamp": pd.to_datetime(["2021-01-01 08:00", "2021-01-01 13:00", "2021-01-02 08:00",
                                     "2021-01-05 08:00"]),
        "pain": [10, 20, 30, 50],
    })
    feats, comp = ema_statistics(ema, ["pain"], patients=["a", "b", "c"])
    assert feats.loc["a", "pain_mean"] == 20
    assert comp.loc["a", "n_days"] == 2 and comp.loc["a", "n_prompts"] == 3
    assert feats.loc["c"].isna().all()  # no EMA -> NaN, imputed downstream


def test_preprocessor_fits_on_train_and_drops_correlated(cohort):
    views, y = cohort.views, cohort.y
    prep = MultiViewPreprocessor().fit(views, y)
    out = prep.transform(views)
    assert set(out) == set(views)
    assert all(not np.isnan(x).any() for x in out.values())
    # bmi and its near-duplicate can never both survive the r > 0.9 filter
    assert not {"bmi", "bmi_copy"} <= set(prep.columns_["redcap"])


def test_classifier_end_to_end(cohort):
    views, y = cohort.views, cohort.y.values
    tr, te = np.arange(200), np.arange(200, 300)
    sub = lambda idx: {k: v.iloc[idx] for k, v in views.items()}
    prep = MultiViewPreprocessor().fit(sub(tr), y[tr])
    clf = UncertaintyAwareClassifier(epochs=40, random_state=0).fit(prep.transform(sub(tr)), y[tr])
    pred = clf.predict_full(prep.transform(sub(te)))

    assert pred.proba.shape == (100, 2)
    np.testing.assert_allclose(pred.proba.sum(1), 1.0, rtol=1e-5)
    assert ((pred.uncertainty > 0) & (pred.uncertainty <= 1)).all()
    assert set(pred.view_uncertainty) == set(views)
    # fused uncertainty is never above the most certain single view
    assert (pred.uncertainty <= np.min(list(pred.view_uncertainty.values()), axis=0) + 1e-6).all()
    # the model learns (loss itself can rise while the KL weight is annealed up)
    train_auc = evaluate(y[tr], clf.predict_proba(prep.transform(sub(tr)))[:, 1])["auroc"]
    assert train_auc > 0.7

    m = evaluate(y[te], pred.proba[:, 1])
    assert 0 <= m["auroc"] <= 1
    curve = uncertainty_threshold_curve(y[te], pred.proba[:, 1], pred.uncertainty)
    assert {"threshold", "auroc", "auprc", "coverage"} <= set(curve.columns)
