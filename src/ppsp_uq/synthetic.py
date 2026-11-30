"""Synthetic perioperative cohort that mirrors the *structure* of the study data.

The real P5 data are protected health information and cannot be shared.  This
module generates a fully synthetic cohort with the same five views, similar
dimensionality, missingness and class balance, so every example in this
repository runs end-to-end.  **No real patient data is used or encoded here.**
Numbers produced on synthetic data will not match the paper.

Design
------
A latent risk score ``z ~ N(0, 1)`` drives the binary outcome
(``P(y=1) = sigmoid(-1.15 + 1.3 z)``, ~28% prevalence, matching 217/782).
Each view observes ``z`` through a different number of informative features,
signal strength and missingness pattern:

==============  ========  ==================  ===============================
view            features  missingness         signal
==============  ========  ==================  ===============================
redcap          35        ~3% (cellwise)      strongest
diagnosis       25 binary absent -> 0         moderate
vitals          10        ~12% (cellwise)     weak
labs            10        ~76% (most pts none) weak
ema (raw)       8 items   ~1/3 pts no EMA     moderate; noisier with low compliance
==============  ========  ==================  ===============================

EMA is generated as raw prompts (1-3 per day for 1-30 days) so the full
raw-prompts -> statistics pipeline can be exercised.  The generator is not
designed to reproduce the paper's real-data findings on EMA compliance and
uncertainty (Section 5.5); those come from the clinical cohort.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .preprocessing import ema_statistics

__all__ = ["SyntheticCohort", "make_synthetic_cohort", "EMA_ITEMS", "VIEW_ORDER"]

EMA_ITEMS = (
    "pain_intensity",
    "pain_interference",
    "catastrophizing",
    "tiredness",
    "depressed",
    "anxious",
    "sleep_trouble",
    "medication_need",
)
VIEW_ORDER = ("diagnosis", "labs", "vitals", "redcap", "ema")


@dataclass
class SyntheticCohort:
    views: dict[str, pd.DataFrame]   # raw (unimputed) feature tables, indexed by patient_id
    y: pd.Series                     # binary outcome (1 = PPSP)
    ema_long: pd.DataFrame           # raw EMA prompts, one row per answered prompt
    ema_compliance: pd.DataFrame     # n_prompts / n_days / prompts_per_day (NaN = no EMA)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _continuous_view(rng, z, n_feat, n_inf, loading, prefix, names=None):
    n = len(z)
    X = rng.normal(size=(n, n_feat))
    w = np.zeros(n_feat)
    w[:n_inf] = rng.uniform(0.5, 1.0, n_inf) * loading * rng.choice([-1, 1], n_inf)
    X = X + np.outer(z, w)
    cols = list(names or []) + [f"{prefix}_{i:02d}" for i in range(len(names or []), n_feat)]
    return pd.DataFrame(X, columns=cols)


def make_synthetic_cohort(n_patients: int = 782, random_state: int = 0) -> SyntheticCohort:
    rng = np.random.default_rng(random_state)
    ids = pd.Index([f"SYN{i:04d}" for i in range(n_patients)], name="patient_id")
    z = rng.normal(size=n_patients)
    y = rng.binomial(1, _sigmoid(-1.15 + 1.3 * z))

    # --- REDCap surveys: strongest signal, a correlated pair to exercise the r>0.9 filter
    redcap = _continuous_view(
        rng, z, 35, 10, 0.45, "survey",
        names=["pcs_rumination", "pcs_magnification", "pcs_helplessness", "promis_anxiety",
               "promis_depression", "baseline_pain", "stroop_word", "stroop_color", "age", "bmi"],
    )
    redcap["bmi_copy"] = redcap["bmi"] + rng.normal(scale=0.05, size=n_patients)
    redcap = redcap.mask(rng.random(redcap.shape) < 0.03)

    # --- Diagnoses: binary, absent means "not documented"
    base = rng.uniform(0.03, 0.3, 25)
    slope = np.r_[rng.uniform(0.4, 0.9, 7), np.zeros(18)]
    p = _sigmoid(np.log(base / (1 - base)) + np.outer(z, slope))
    dx_names = ["dx_chronic_pain", "dx_depression", "dx_anxiety", "dx_fibromyalgia", "dx_opioid_use",
                "dx_obesity", "dx_migraine"] + [f"dx_other_{i:02d}" for i in range(18)]
    diagnosis = pd.DataFrame(rng.binomial(1, p).astype(float), columns=dx_names)
    diagnosis = diagnosis.mask(diagnosis == 0)  # only positives are documented

    # --- Vital signs: weak signal, ~12% missing
    vitals = _continuous_view(rng, z, 10, 4, 0.25, "vital",
                              names=["pulse", "spo2", "resp_rate", "sbp", "dbp"])
    vitals = vitals.mask(rng.random(vitals.shape) < 0.12)

    # --- Labs: weak signal; most patients have no labs at all
    labs = _continuous_view(rng, z, 10, 4, 0.3, "lab",
                            names=["albumin", "creatinine", "glucose", "hemoglobin", "potassium",
                                   "sodium", "wbc"])
    has_labs = rng.random(n_patients) < 0.28
    labs = labs.mask(~has_labs[:, None] | (rng.random(labs.shape) < 0.15))

    for df in (redcap, diagnosis, vitals, labs):
        df.index = ids

    # --- EMA: raw prompts; mean level tracks z, within-person noise is large
    does_ema = rng.random(n_patients) < 0.67
    loadings = rng.uniform(6, 14, len(EMA_ITEMS))
    rows = []
    start = pd.Timestamp("2021-09-01")
    for i in np.where(does_ema)[0]:
        n_days = int(np.clip(rng.geometric(1 / 9.5), 1, 30))
        per_day = rng.choice([1, 2, 3], p=[0.2, 0.3, 0.5])
        person = 35 + loadings * z[i] + rng.normal(scale=8, size=len(EMA_ITEMS))
        day0 = start + pd.Timedelta(days=int(rng.integers(0, 300)))
        for d in range(n_days):
            for k in range(per_day):
                if rng.random() < 0.15:  # missed prompt
                    continue
                resp = np.clip(person + rng.normal(scale=22, size=len(EMA_ITEMS)), 0, 100)
                ts = day0 + pd.Timedelta(days=d, hours=8 + 5 * k)
                rows.append([ids[i], ts, *np.round(resp)])
    ema_long = pd.DataFrame(rows, columns=["patient_id", "timestamp", *EMA_ITEMS])
    ema, compliance = ema_statistics(ema_long, EMA_ITEMS, patients=ids)

    views = {"diagnosis": diagnosis, "labs": labs, "vitals": vitals, "redcap": redcap, "ema": ema}
    return SyntheticCohort(views=views, y=pd.Series(y, index=ids, name="ppsp"),
                           ema_long=ema_long, ema_compliance=compliance)
