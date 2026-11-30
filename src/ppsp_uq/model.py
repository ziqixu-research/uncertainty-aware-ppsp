"""Uncertainty-aware multi-view classifier (evidential heads + Dempster fusion).

Each data source ("view") gets its own small network that outputs non-negative
*evidence* for every class.  Evidence + 1 parameterises a Dirichlet, which gives a
per-view prediction and a per-view uncertainty ``u_v = K / S_v``.  The views are
then fused with Dempster's rule, so views with low uncertainty for a given patient
dominate that patient's final prediction.

The architecture follows Trusted Multi-View Classification (Han et al., ICLR 2021;
https://github.com/Han-Zongbo/TMC): per-view evidential heads, Dempster fusion,
and a loss summed over every view plus the fused opinion.

The estimator follows scikit-learn conventions (``fit`` / ``predict_proba``) but
takes a ``dict`` of views instead of a single matrix.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import torch
import torch.nn as nn

from .evidential import edl_digamma_loss
from .fusion import dempster_combine

__all__ = ["ViewHead", "EvidentialMultiViewNet", "UncertaintyAwareClassifier", "Prediction"]

ArrayLike = np.ndarray


class ViewHead(nn.Module):
    """MLP that maps one view's features to non-negative class evidence."""

    def __init__(self, in_dim: int, n_classes: int = 2, hidden: int = 32, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
            nn.Softplus(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EvidentialMultiViewNet(nn.Module):
    def __init__(self, dims: list[int], n_classes: int = 2, hidden: int = 32, dropout: float = 0.2):
        super().__init__()
        self.n_classes = n_classes
        self.heads = nn.ModuleList(ViewHead(d, n_classes, hidden, dropout) for d in dims)

    def forward(self, views: list[torch.Tensor]) -> tuple[list[torch.Tensor], torch.Tensor]:
        alphas = [head(x) + 1.0 for head, x in zip(self.heads, views)]
        return alphas, dempster_combine(alphas)

    def loss(self, views: list[torch.Tensor], y: torch.Tensor, epoch: int, annealing_epochs: int) -> torch.Tensor:
        alphas, fused = self(views)
        total = edl_digamma_loss(fused, y, epoch, annealing_epochs)
        for a in alphas:
            total = total + edl_digamma_loss(a, y, epoch, annealing_epochs)
        return total.mean()


@dataclass
class Prediction:
    """Output of :meth:`UncertaintyAwareClassifier.predict_full`."""

    proba: np.ndarray            # (n, K) fused expected class probabilities
    uncertainty: np.ndarray      # (n,)   fused uncertainty  u = K / S
    view_proba: dict             # name -> (n, K)
    view_uncertainty: dict       # name -> (n,)


class UncertaintyAwareClassifier:
    """Trusted multi-view classifier for tabular clinical + mobile-sensing data.

    Parameters
    ----------
    hidden, dropout
        Size of the per-view hidden layer and its dropout rate.
    lr, weight_decay
        Adam settings (the paper grid-searches ``lr in {5e-4, 1e-3, 1e-2, 1e-1}`` and
        ``weight_decay in {1e-4, 1e-3, 1e-2}``).
    epochs, batch_size
        Training length.
    annealing_epochs
        Epochs over which the KL regulariser is ramped from 0 to 1.
    oversample
        Randomly oversample the minority class in the *training* data (the paper
        uses random over-sampling on each training fold).
    random_state
        Seed for weight init, shuffling and oversampling.
    """

    def __init__(
        self,
        hidden: int = 32,
        dropout: float = 0.2,
        lr: float = 1e-3,
        weight_decay: float = 1e-3,
        epochs: int = 150,
        batch_size: int = 64,
        annealing_epochs: int = 50,
        oversample: bool = True,
        random_state: int | None = 0,
        device: str = "cpu",
    ):
        self.hidden = hidden
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.annealing_epochs = annealing_epochs
        self.oversample = oversample
        self.random_state = random_state
        self.device = device

    # ------------------------------------------------------------------ utils
    def _to_tensors(self, views: Mapping[str, ArrayLike]) -> list[torch.Tensor]:
        missing = [v for v in self.view_names_ if v not in views]
        if missing:
            raise KeyError(f"missing views: {missing}")
        out = []
        for name in self.view_names_:
            x = np.asarray(views[name], dtype=np.float32)
            if np.isnan(x).any():
                raise ValueError(f"view '{name}' contains NaN; impute first (see MultiViewPreprocessor)")
            out.append(torch.from_numpy(x).to(self.device))
        return out

    # -------------------------------------------------------------------- API
    def fit(self, views: Mapping[str, ArrayLike], y: ArrayLike) -> "UncertaintyAwareClassifier":
        rng = np.random.default_rng(self.random_state)
        if self.random_state is not None:
            torch.manual_seed(self.random_state)

        self.view_names_ = list(views.keys())
        y = np.asarray(y).astype(int)
        self.classes_ = np.unique(y)
        n_classes = max(2, int(y.max()) + 1)

        idx = np.arange(len(y))
        if self.oversample:
            counts = np.bincount(y, minlength=n_classes)
            extra = [rng.choice(np.where(y == c)[0], counts.max() - counts[c], replace=True)
                     for c in range(n_classes) if 0 < counts[c] < counts.max()]
            idx = np.concatenate([idx, *extra]) if extra else idx

        X = self._to_tensors(views)
        yt = torch.from_numpy(y).to(self.device)
        dims = [x.shape[1] for x in X]
        self.net_ = EvidentialMultiViewNet(dims, n_classes, self.hidden, self.dropout).to(self.device)
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        self.loss_curve_ = []
        for epoch in range(1, self.epochs + 1):
            self.net_.train()
            perm = rng.permutation(idx)
            epoch_loss = 0.0
            for start in range(0, len(perm), self.batch_size):
                b = torch.from_numpy(perm[start:start + self.batch_size]).to(self.device)
                loss = self.net_.loss([x[b] for x in X], yt[b], epoch, self.annealing_epochs)
                opt.zero_grad()
                loss.backward()
                opt.step()
                epoch_loss += loss.item() * len(b)
            self.loss_curve_.append(epoch_loss / len(perm))
        return self

    @torch.no_grad()
    def predict_full(self, views: Mapping[str, ArrayLike]) -> Prediction:
        self.net_.eval()
        alphas, fused = self.net_(self._to_tensors(views))
        K = fused.shape[-1]

        def proba(a):
            return (a / a.sum(-1, keepdim=True)).cpu().numpy()

        def unc(a):
            return (K / a.sum(-1)).cpu().numpy()

        return Prediction(
            proba=proba(fused),
            uncertainty=unc(fused),
            view_proba={n: proba(a) for n, a in zip(self.view_names_, alphas)},
            view_uncertainty={n: unc(a) for n, a in zip(self.view_names_, alphas)},
        )

    def predict_proba(self, views: Mapping[str, ArrayLike]) -> np.ndarray:
        return self.predict_full(views).proba

    def predict_uncertainty(self, views: Mapping[str, ArrayLike]) -> np.ndarray:
        return self.predict_full(views).uncertainty

    def predict(self, views: Mapping[str, ArrayLike]) -> np.ndarray:
        return self.predict_proba(views).argmax(1)
