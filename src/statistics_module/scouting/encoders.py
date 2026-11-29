"""Frozen 2025 v3 encoders: AE3 (outfield), AE3b (goalkeepers), T4 (teams and leagues).

Everything inference needs is read from the model's settings file in
`scouting/models/`, so new seasons get exactly the preprocessing the models were
trained with (fitted on the 2025 training players/teams):

- AE3 / AE3b input (archive auto_encoder/preprocessing.py + global_traits.py):
  raw traits scaled by the saved median/IQR, global trait levels recomputed with the
  saved shrinkage parameters, one availability input per masked trait.
- T4 input (archive team_embedding/experiments.py, GlobalTeamPreprocessor):
  raw/3 and tanh levels of the 123 team features, plus one availability input each.
The encoder output is L2-normalised (as in training exports).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

MODELS_DIR = Path(__file__).resolve().parent / "models"


class PlayerAutoencoder(nn.Module):
    def __init__(self, feature_count: int, embedding_size: int = 16, availability_count: int = 3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(feature_count + availability_count, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, embedding_size),
        )
        self.decoder = nn.Sequential(
            nn.Linear(embedding_size, 32), nn.ReLU(),
            nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, feature_count),
        )


class TeamAutoencoder(nn.Module):
    def __init__(self, input_size: int, output_size: int, embedding_size: int = 16):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_size, 64), nn.ReLU(),
                                     nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, embedding_size))
        self.decoder = nn.Sequential(nn.Linear(embedding_size, 32), nn.ReLU(),
                                     nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, output_size))


@lru_cache(maxsize=None)
def settings(name: str) -> dict:
    return json.loads((MODELS_DIR / f"{name}.json").read_text(encoding="utf-8"))


def _state(name: str) -> dict:
    return torch.load(MODELS_DIR / f"{name}.pt", map_location="cpu", weights_only=True)


def _normalise(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all() or np.any(norms < 1e-8):
        raise ValueError("Encoder produced non-finite or zero-length embeddings")
    return vectors / norms


# -- players -----------------------------------------------------------------------

def global_trait_levels(profiles: pd.DataFrame, parameters: dict) -> pd.DataFrame:
    """trait_level_* recomputed with the saved training shrinkage/scaling parameters."""
    output = pd.DataFrame(index=profiles.index)
    for name, params in parameters.items():
        raw = pd.to_numeric(profiles[f"raw_{name}"], errors="coerce")
        sample = pd.to_numeric(profiles[params["sample_column"]], errors="coerce").clip(lower=0)
        weight = sample / (sample + params["opportunity_prior_q25"])
        adjusted = (weight * raw + (1 - weight) * params["raw_median"]).where(raw.notna())
        scale = params["adjusted_scale"]
        robust = (adjusted - params["adjusted_median"]) / scale if scale else adjusted.where(adjusted.isna(), 0.0)
        output[f"trait_level_{name}"] = 50 + 50 * np.tanh(robust.clip(-3, 3))
    return output


def player_inputs(profiles: pd.DataFrame, model: str) -> np.ndarray:
    """Model input matrix for AE3 ("ae3") or AE3b ("ae3b") from trait profiles."""
    config = settings(model)
    prep = config["preprocessing"]
    columns = prep["features"]
    raw_columns = [c for c in columns if c.startswith("raw_")]
    traits = [c.removeprefix("raw_") for c in raw_columns]
    masked = prep.get("physical_features") or prep.get("masked_features") or []
    centers = np.asarray(prep.get("raw_medians_all_outfield") or prep.get("raw_medians_all_goalkeepers"), dtype=float)
    scales = np.asarray(prep.get("raw_iqrs_all_outfield") or prep.get("raw_iqrs_all_goalkeepers"), dtype=float)

    frame = profiles.copy()
    for column, values in global_trait_levels(frame, config["global_trait_levels"]["parameters"]).items():
        frame[column] = values
    n = len(frame)
    targets = np.empty((n, len(columns)), dtype=np.float32)
    available = np.empty((n, len(masked)), dtype=np.float32)
    masked_index = [traits.index(name) for name in masked]
    raw = frame[raw_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float, copy=True)
    if np.isinf(raw).any():
        raise ValueError("Infinite raw features are not supported")
    for slot, index in enumerate(masked_index):
        available[:, slot] = np.isfinite(raw[:, index]).astype(np.float32)
    for j in range(len(traits)):
        raw[~np.isfinite(raw[:, j]), j] = centers[j] if j in masked_index else 0.0
    targets[:, :len(traits)] = np.clip((raw - centers) / scales, -3, 3) / 3
    levels = frame[columns[len(traits):]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float, copy=True)
    source_raw = frame[raw_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    for index in masked_index:
        missing = ~np.isfinite(levels[:, index]) | ~np.isfinite(source_raw[:, index])
        levels[missing, index] = 50.0
    levels = np.nan_to_num(levels, nan=0.0)
    targets[:, len(traits):] = (np.clip(levels, 0, 100) - 50) / 50
    if not np.isfinite(targets).all():
        raise ValueError("Preprocessing produced non-finite feature values")
    return np.concatenate((targets, available), axis=1)


def encode_players(profiles: pd.DataFrame, model: str) -> np.ndarray:
    """L2-normalised 16-D vectors, one per profile row."""
    if profiles.empty:
        return np.empty((0, settings(model)["embedding_size"]), dtype=float)
    inputs = player_inputs(profiles, model)
    config = settings(model)
    masked = config["preprocessing"].get("physical_features") or config["preprocessing"].get("masked_features") or []
    network = PlayerAutoencoder(config["feature_count"], config["embedding_size"], len(masked))
    network.load_state_dict(_state(model))
    network.eval()
    with torch.no_grad():
        vectors = network.encoder(torch.from_numpy(inputs)).numpy().astype(float)
    return _normalise(vectors)


# -- teams and leagues ---------------------------------------------------------------

def team_inputs(profiles: pd.DataFrame) -> np.ndarray:
    prep = settings("t4")["preprocessing"]
    columns = prep["feature_columns"]
    center = np.asarray(prep["center_median"], dtype=float)
    scale = np.asarray(prep["iqr_scale"], dtype=float)
    available = np.asarray([c not in set(prep["unavailable_training_features"]) for c in columns])
    raw = profiles[columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if np.isinf(raw).any():
        raise ValueError("Infinite team feature value")
    mask = np.isfinite(raw) & available
    robust = np.clip((np.where(mask, raw, center) - center) / scale, -3, 3)
    return np.concatenate((robust / 3, np.tanh(robust), mask.astype(float)), axis=1).astype(np.float32)


def encode_teams(profiles: pd.DataFrame) -> np.ndarray:
    """L2-normalised T4 vectors for team or league profile rows (any position)."""
    config = settings("t4")
    if profiles.empty:
        return np.empty((0, config["embedding_size"]), dtype=float)
    inputs = team_inputs(profiles)
    features = len(config["preprocessing"]["feature_columns"])
    network = TeamAutoencoder(inputs.shape[1], 2 * features, config["embedding_size"])
    network.load_state_dict(_state("t4"))
    network.eval()
    with torch.no_grad():
        vectors = network.encoder(torch.from_numpy(inputs)).numpy().astype(float)
    return _normalise(vectors)
