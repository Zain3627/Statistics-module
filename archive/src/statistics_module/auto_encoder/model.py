"""Shared player encoder (outfield or goalkeeper) and masked reconstruction objective."""

import torch
from torch import nn


class PlayerAutoencoder(nn.Module):
    def __init__(self, feature_count: int, embedding_size: int = 16, league_count: int = 0,
                 availability_count: int = 3):
        super().__init__()
        # Inputs: features, one availability indicator per masked trait, league one-hot.
        self.encoder = nn.Sequential(
            nn.Linear(feature_count + availability_count + league_count, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, embedding_size),
        )
        self.decoder = nn.Sequential(
            nn.Linear(embedding_size, 32), nn.ReLU(),
            nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, feature_count + league_count),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(inputs))


def reconstruction_loss(
    prediction: torch.Tensor, target: torch.Tensor, observed: torch.Tensor,
    raw_count: int = 70, *, feature_count: int | None = None,
    league_weight: float = 0.25,
) -> torch.Tensor:
    """Equal-weight feature blocks plus a separate weighted one-hot league block."""
    errors = (prediction - target).square() * observed
    def block(start: int, end: int) -> torch.Tensor:
        count = observed[:, start:end].sum().clamp(min=1)
        return errors[:, start:end].sum() / count

    feature_count = feature_count or target.shape[1]
    raw = block(0, raw_count)
    base = raw if feature_count == raw_count else (raw + block(raw_count, feature_count)) / 2
    return base if feature_count == target.shape[1] else base + league_weight * block(feature_count, target.shape[1])
