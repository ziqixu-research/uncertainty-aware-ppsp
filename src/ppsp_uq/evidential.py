"""Evidential deep learning loss, as used in Eq. 2 of the paper.

References
----------
Sensoy, Kaplan, Kandemir. "Evidential Deep Learning to Quantify Classification
Uncertainty." NeurIPS 2018. https://arxiv.org/abs/1806.01768
Han, Zhang, Fu, Zhou. "Trusted Multi-View Classification." ICLR 2021.
https://github.com/Han-Zongbo/TMC
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = ["kl_to_uniform_dirichlet", "edl_digamma_loss"]


def kl_to_uniform_dirichlet(alpha: torch.Tensor) -> torch.Tensor:
    """KL( Dir(alpha) || Dir(1, ..., 1) ) for each row; shape ``(n,)``."""
    K = alpha.shape[-1]
    S = alpha.sum(dim=-1, keepdim=True)
    log_norm = (
        torch.lgamma(S).squeeze(-1)
        - torch.lgamma(alpha).sum(-1)
        - torch.lgamma(torch.tensor(float(K), device=alpha.device))
    )
    digamma_term = ((alpha - 1.0) * (torch.digamma(alpha) - torch.digamma(S))).sum(-1)
    return log_norm + digamma_term


def edl_digamma_loss(
    alpha: torch.Tensor,
    target: torch.Tensor,
    epoch: int,
    annealing_epochs: int = 50,
) -> torch.Tensor:
    """Adjusted cross-entropy + annealed KL regulariser, per sample; shape ``(n,)``.

    ``L = sum_j y_j (psi(S) - psi(alpha_j)) + lambda_t * KL(Dir(alpha_tilde) || Dir(1))``

    where ``alpha_tilde`` removes the evidence of the true class, so the KL term only
    penalises evidence for *wrong* classes, and ``lambda_t = min(1, epoch / annealing_epochs)``.
    """
    K = alpha.shape[-1]
    y = F.one_hot(target.long(), num_classes=K).to(alpha.dtype)
    S = alpha.sum(dim=-1, keepdim=True)
    ce = (y * (torch.digamma(S) - torch.digamma(alpha))).sum(-1)

    coef = min(1.0, epoch / max(1, annealing_epochs))
    alpha_tilde = y + (1.0 - y) * alpha
    return ce + coef * kl_to_uniform_dirichlet(alpha_tilde)
