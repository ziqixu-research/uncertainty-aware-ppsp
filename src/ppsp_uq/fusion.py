"""Subjective-logic opinions and Dempster's rule of combination.

A K-class Dirichlet with concentration ``alpha`` (shape ``(n, K)``) is mapped to a
subjective opinion

    S   = sum_k alpha_k
    b_k = (alpha_k - 1) / S        (belief mass for class k)
    u   = K / S                    (uncertainty mass)

so that ``u + sum_k b_k = 1`` (Eq. 1 in the paper).  Two opinions are fused with
the reduced Dempster rule (Eq. 3):

    C   = sum_{i != j} b1_i * b2_j                      (conflict)
    b_k = (b1_k * b2_k + b1_k * u2 + b2_k * u1) / (1 - C)
    u   = (u1 * u2) / (1 - C)

The rule is commutative and associative, so fusing a list of views left-to-right
gives the same result regardless of order.

Reference
---------
Han, Zhang, Fu, Zhou. "Trusted Multi-View Classification." ICLR 2021.
https://openreview.net/forum?id=OOsR8BzCnl5 -- official code: https://github.com/Han-Zongbo/TMC
"""

from __future__ import annotations

from typing import Sequence

import torch

__all__ = [
    "alpha_to_opinion",
    "opinion_to_alpha",
    "dempster_combine_pair",
    "dempster_combine",
]


def alpha_to_opinion(alpha: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(belief, uncertainty)`` with shapes ``(n, K)`` and ``(n, 1)``."""
    K = alpha.shape[-1]
    S = alpha.sum(dim=-1, keepdim=True)
    return (alpha - 1.0) / S, K / S


def opinion_to_alpha(belief: torch.Tensor, uncertainty: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`alpha_to_opinion`."""
    K = belief.shape[-1]
    S = K / uncertainty
    return belief * S + 1.0


def dempster_combine_pair(alpha1: torch.Tensor, alpha2: torch.Tensor) -> torch.Tensor:
    """Fuse two Dirichlet opinions with Dempster's rule; returns fused ``alpha``."""
    b1, u1 = alpha_to_opinion(alpha1)
    b2, u2 = alpha_to_opinion(alpha2)

    outer = b1.unsqueeze(2) * b2.unsqueeze(1)                       # (n, K, K)
    conflict = outer.sum(dim=(1, 2)) - outer.diagonal(dim1=1, dim2=2).sum(-1)
    norm = (1.0 - conflict).unsqueeze(-1)                           # (n, 1)

    b = (b1 * b2 + b1 * u2 + b2 * u1) / norm
    u = (u1 * u2) / norm
    return opinion_to_alpha(b, u)


def dempster_combine(alphas: Sequence[torch.Tensor]) -> torch.Tensor:
    """Fuse any number of views by applying :func:`dempster_combine_pair` in turn."""
    if len(alphas) == 0:
        raise ValueError("need at least one view")
    fused = alphas[0]
    for a in alphas[1:]:
        fused = dempster_combine_pair(fused, a)
    return fused
