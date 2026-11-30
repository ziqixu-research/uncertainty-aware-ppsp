# Uncertainty-Aware Fusion of Mobile Sensing and Clinical Data

[![Paper](https://img.shields.io/badge/IMWUT-2025-blue)](https://doi.org/10.1145/3729488)
[![Tests](https://github.com/ziqixu-research/uncertainty-aware-ppsp/actions/workflows/tests.yml/badge.svg)](https://github.com/ziqixu-research/uncertainty-aware-ppsp/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Reference implementation of

> **Incorporating Uncertainty in Predictive Models Using Mobile Sensing and Clinical Data: A Case Study on Persistent Post-Surgical Pain**
> Ziqi Xu, Jingwen Zhang, Simon Haroutounian, Hanyang Liu, Zihan Cao, Gabrielle Rose Messner, Harutyun B. Alaverdyan, Saivee Ahuja, Rahual Koshy, Joel Hanns, Madelyn Frumkin, Thomas L. Rodebaugh, Chenyang Lu
> *Proc. ACM on Interactive, Mobile, Wearable and Ubiquitous Technologies (IMWUT / UbiComp 2025)*, 9(2), Article 58.
> [doi:10.1145/3729488](https://doi.org/10.1145/3729488)

Smartphone surveys (ecological momentary assessment, EMA) capture how patients feel day to day, but their quality varies a lot from patient to patient: some respond diligently, others rarely. Clinical records (labs, vitals, diagnoses, surveys) are also incomplete in different ways for different people. Instead of concatenating everything and trusting every source equally, this model:

1. learns a separate **evidential classifier per data source**, each outputting a prediction *and* an uncertainty;
2. **fuses the sources with Dempster's rule**, so for each patient the more reliable sources carry more weight;
3. returns a **calibrated risk with an uncertainty score**, which clinicians can use to decide when to trust the model and when to look closer.

```mermaid
flowchart LR
    A[EMA surveys] --> HA[evidential head] --> OA["opinion (b, u)"]
    B[Lab tests] --> HB[evidential head] --> OB["opinion (b, u)"]
    C[Vital signs] --> HC[evidential head] --> OC["opinion (b, u)"]
    D[Diagnoses] --> HD[evidential head] --> OD["opinion (b, u)"]
    E[Surveys / demographics] --> HE[evidential head] --> OE["opinion (b, u)"]
    OA & OB & OC & OD & OE --> F{{Dempster's rule}} --> G["risk + uncertainty"]
```

In the paper's prospective cohort of 782 surgical patients, the model reached **AUROC 0.739 / AUPRC 0.514**, beating early-, intermediate- and late-fusion baselines while being the best calibrated (Brier 0.202). Its uncertainty was informative: discrimination was substantially higher on low-uncertainty patients.

## Installation

```bash
git clone https://github.com/ziqixu-research/uncertainty-aware-ppsp.git
cd uncertainty-aware-ppsp
pip install -e ".[examples]"
```

Requires Python ≥ 3.9 and PyTorch; runs on CPU in a few seconds per fold.

## Quick start

```python
from ppsp_uq import MultiViewPreprocessor, UncertaintyAwareClassifier, make_synthetic_cohort

cohort = make_synthetic_cohort()                  # dict of per-view DataFrames + outcome
views, y = cohort.views, cohort.y.values

prep = MultiViewPreprocessor(binary_views=["diagnosis"])   # impute, de-correlate, select, scale
X = prep.fit_transform(views, y)                  # fit on training data only in practice

clf = UncertaintyAwareClassifier(lr=1e-3, weight_decay=1e-3).fit(X, y)
pred = clf.predict_full(X)
pred.proba[:, 1]          # fused risk
pred.uncertainty          # fused uncertainty in (0, 1]
pred.view_uncertainty     # {"ema": ..., "labs": ..., ...} per patient
```

Use your own data by passing one `pandas.DataFrame` per view (same patient index, raw values with `NaN`s). Raw EMA prompts can be summarised with `ppsp_uq.ema_statistics`.

## Examples

| Notebook | What it shows |
|---|---|
| [`01_quickstart.ipynb`](examples/01_quickstart.ipynb) | Dempster fusion by hand, training the model, reading per-patient, per-view uncertainty |
| [`02_paper_analyses.ipynb`](examples/02_paper_analyses.ipynb) | The paper's evaluation protocol: 10-fold CV vs. early-fusion baselines, metrics at 85% sensitivity, calibration, uncertainty-threshold analysis, per-view and incremental-view studies |

<p align="center"><img src="docs/uncertainty_threshold.png" width="520" alt="AUROC and AUPRC increase as only lower-uncertainty patients are kept"></p>
<p align="center"><sub>Keeping only patients below an uncertainty threshold raises AUROC and AUPRC (synthetic data, cf. Fig. 2 of the paper).</sub></p>

## Data availability

The study data (P5 study, NCT04864275) contain protected health information and **cannot be shared**. All examples use a synthetic cohort (`ppsp_uq.synthetic`) with the same five data sources, similar dimensionality, missingness and class balance. Results on synthetic data illustrate the pipeline and **do not reproduce the numbers in the paper**.

## Repository layout

```
src/ppsp_uq/
  fusion.py         subjective-logic opinions and Dempster's rule
  evidential.py     evidential (Dirichlet) loss with annealed KL regulariser
  model.py          UncertaintyAwareClassifier (scikit-learn style API)
  preprocessing.py  EMA summary statistics; per-view imputation, r > 0.9 filter, univariate selection
  metrics.py        AUROC/AUPRC, metrics at fixed sensitivity, calibration, uncertainty-threshold curves
  evaluation.py     leakage-free cross-validation for the model and early-fusion baselines
  synthetic.py      synthetic multi-view cohort generator
examples/           Jupyter notebooks
tests/              unit tests (pytest)
```

## Citation

```bibtex
@article{xu2025incorporating,
  title     = {Incorporating Uncertainty in Predictive Models Using Mobile Sensing and Clinical Data:
               A Case Study on Persistent Post-Surgical Pain},
  author    = {Xu, Ziqi and Zhang, Jingwen and Haroutounian, Simon and Liu, Hanyang and Cao, Zihan and
               Messner, Gabrielle Rose and Alaverdyan, Harutyun B. and Ahuja, Saivee and Koshy, Rahual and
               Hanns, Joel and Frumkin, Madelyn and Rodebaugh, Thomas L. and Lu, Chenyang},
  journal   = {Proceedings of the ACM on Interactive, Mobile, Wearable and Ubiquitous Technologies},
  volume    = {9},
  number    = {2},
  articleno = {58},
  year      = {2025},
  doi       = {10.1145/3729488}
}
```

## Acknowledgements

The multi-view evidential fusion builds on **Trusted Multi-View Classification** by Han et al. ([ICLR 2021](https://arxiv.org/abs/2102.02051); [code](https://github.com/Han-Zongbo/TMC)) and on evidential deep learning by Sensoy et al. ([NeurIPS 2018](https://arxiv.org/abs/1806.01768)). Please cite these works as well if you use the method. This repository is an independent re-implementation for tabular clinical and mobile-sensing data.

Developed at the [AI for Health Institute](https://aihealth.wustl.edu/), Washington University in St. Louis.
