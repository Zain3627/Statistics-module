"""AE v3 loss terms, shared by the player and team autoencoders.

v3 loss = group-balanced reconstruction + alpha * variance penalty + beta * covariance penalty

The two penalties are the variance and covariance terms of VICReg (Bardes, Ponce
& LeCun, "VICReg: Variance-Invariance-Covariance Regularization for
Self-Supervised Learning", ICLR 2022, arXiv:2105.04906), applied to the
unnormalised bottleneck of each batch. VICReg's invariance term is not used: an
autoencoder sees one profile per player, not two augmented views; reconstruction
keeps the embedding informative instead.
"""

from __future__ import annotations

import torch

EPSILON = 1e-4


def group_balanced_block(errors: torch.Tensor, observed: torch.Tensor, groups: list[list[int]],
                         offset: int = 0) -> torch.Tensor:
    """Masked MSE averaged inside each group, then averaged over groups with observed cells.

    ``errors`` are squared errors (rows x columns); ``groups`` hold column indices relative
    to ``offset``. A group with no observed cell in the batch (e.g. physical data missing for
    every row) is left out instead of counting as a perfect zero.
    """
    losses = []
    for group in groups:
        columns = [offset + index for index in group]
        mask = observed[:, columns]
        count = mask.sum()
        if count > 0:
            losses.append((errors[:, columns] * mask).sum() / count)
    if not losses:
        return errors.sum() * 0
    return torch.stack(losses).mean()


def group_balanced_reconstruction(prediction: torch.Tensor, target: torch.Tensor, observed: torch.Tensor,
                                  groups: list[list[int]], raw_count: int, *, feature_count: int | None = None,
                                  league_weight: float = 0.25) -> torch.Tensor:
    """v3 counterpart of ``reconstruction_loss``: raw and level blocks are group-balanced, then averaged.

    The optional league one-hot block (after ``feature_count``) keeps its plain masked MSE
    times ``league_weight``, exactly as in v2.
    """
    errors = (prediction - target).square()
    feature_count = feature_count or target.shape[1]
    raw = group_balanced_block(errors, observed, groups, 0)
    base = raw if feature_count == raw_count else (raw + group_balanced_block(errors, observed, groups, raw_count)) / 2
    if feature_count == target.shape[1]:
        return base
    league_mask = observed[:, feature_count:]
    league = (errors[:, feature_count:] * league_mask).sum() / league_mask.sum().clamp(min=1)
    return base + league_weight * league


def variance_penalty(z: torch.Tensor) -> torch.Tensor:
    """VICReg variance term: mean over dimensions of max(0, 1 - std); 0 when every std >= 1."""
    if z.shape[0] < 2:
        return z.sum() * 0
    std = torch.sqrt(z.var(dim=0) + EPSILON)
    return torch.relu(1 - std).mean()


def covariance_penalty(z: torch.Tensor) -> torch.Tensor:
    """VICReg covariance term: sum of squared off-diagonal covariances divided by the dimension count."""
    rows, dimensions = z.shape
    if rows < 2:
        return z.sum() * 0
    centred = z - z.mean(dim=0)
    covariance = centred.T @ centred / (rows - 1)
    off_diagonal = covariance - torch.diag(torch.diagonal(covariance))
    return off_diagonal.square().sum() / dimensions


def v3_settings(alpha: float, beta: float) -> dict[str, float]:
    if alpha < 0 or beta < 0:
        raise ValueError("v3 penalty weights must be non-negative")
    return {"alpha": float(alpha), "beta": float(beta)}
