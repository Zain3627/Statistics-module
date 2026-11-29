"""Reproducible train-only global scaling and missing-data handling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .features import POSITIONS, feature_columns, spec_for


def prepare_profiles(profiles: pd.DataFrame, experiment: str = "ae2") -> pd.DataFrame:
    # AE0b recalculates its position-relative levels after splitting, so it
    # never needs (or trusts) precomputed levels from the source profile.
    required_features = feature_columns("ae0a" if experiment == "ae0b" else experiment)
    required = {"player_id", "player_position", "minutesPlayed", *required_features}
    missing = required - set(profiles.columns)
    if missing:
        raise ValueError(f"Missing profile columns: {sorted(missing)}")
    players = profiles.loc[profiles["player_position"].isin(spec_for(experiment).positions)].copy()
    if players.empty or players["player_id"].isna().any() or players["player_id"].duplicated().any():
        raise ValueError("Expected nonempty eligible-position profiles with unique player IDs")
    return players.reset_index(drop=True)


def assign_splits(players: pd.DataFrame, seed: int, positions: tuple[str, ...] = POSITIONS) -> pd.Series:
    """Stratify once by position; all outfield experiments use the identical assignment."""
    rng = np.random.default_rng(seed)
    result = pd.Series(index=players.index, dtype="str", name="split")
    for position in positions:
        indices = players.index[players["player_position"].eq(position)].to_numpy(copy=True)
        if len(indices) < 10:
            raise ValueError(f"Too few {position} players for train/validation/test")
        rng.shuffle(indices)
        train_end = int(len(indices) * 0.8)
        valid_end = int(len(indices) * 0.9)
        result.loc[indices[:train_end]] = "train"
        result.loc[indices[train_end:valid_end]] = "validation"
        result.loc[indices[valid_end:]] = "test"
    return result


@dataclass
class PreparedInputs:
    inputs: np.ndarray  # feature values followed by one availability indicator per masked trait
    targets: np.ndarray  # just the feature values
    observed: np.ndarray  # zero for masked fields (physical, or AE3b ratios) that were blank


class ProfilePreprocessor:
    """One cohort-wide robust scaler, fitted only on training rows.

    Unmasked missing values are set to zero before fitting. Masked blanks
    (physical traits for outfielders; conditional ratios for AE3b goalkeepers)
    receive a training median internally and are excluded from reconstruction.
    Raw values are capped at +/-3 IQR and divided by 3 to fit [-1, 1].
    """

    def __init__(self, experiment: str):
        self.experiment = experiment
        self.spec = spec_for(experiment)
        self.columns = feature_columns(experiment)
        self.raw_columns = self.spec.raw_columns
        self.centers: list[float] | None = None
        self.scales: list[float] | None = None

    def fit(self, training: pd.DataFrame) -> "ProfilePreprocessor":
        if training.empty:
            raise ValueError("Training set cannot be empty")
        numeric = training[self.raw_columns].apply(pd.to_numeric, errors="coerce")
        for name in self.spec.traits:
            if name not in self.spec.masked:
                numeric[f"raw_{name}"] = numeric[f"raw_{name}"].fillna(0)
        centers = numeric.median().fillna(0)
        iqr = (numeric.quantile(0.75) - numeric.quantile(0.25)).fillna(0)
        self.centers = centers.tolist()
        self.scales = iqr.where(iqr.gt(0), 1.0).tolist()
        return self

    def transform(self, players: pd.DataFrame) -> PreparedInputs:
        if self.centers is None or self.scales is None:
            raise ValueError("Fit the preprocessor before transforming")
        if not set(self.columns).issubset(players.columns):
            raise ValueError("Profiles lack experiment feature columns")
        n = len(players)
        traits = self.spec.traits
        targets = np.empty((n, len(self.columns)), dtype=np.float32)
        observed = np.ones_like(targets)
        available = np.empty((n, len(self.spec.masked)), dtype=np.float32)
        raw_physical = [traits.index(name) for name in self.spec.masked]
        raw = players[self.raw_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float, copy=True)
        if np.isinf(raw).any():
            raise ValueError("Infinite raw features are not supported")
        for mask_index, feature_index in enumerate(raw_physical):
            present = np.isfinite(raw[:, feature_index])
            available[:, mask_index] = present.astype(np.float32)
            observed[:, feature_index] = present.astype(np.float32)
        centers = np.asarray(self.centers)
        scales = np.asarray(self.scales)
        for j in range(len(traits)):
            raw[~np.isfinite(raw[:, j]), j] = centers[j] if j in raw_physical else 0.0
        targets[:, :len(traits)] = np.clip((raw - centers) / scales, -3, 3) / 3
        if self.experiment != "ae1":
            levels = players[self.columns[len(traits):]].apply(
                pd.to_numeric, errors="coerce"
            ).to_numpy(dtype=float, copy=True)
            if np.isinf(levels).any():
                raise ValueError("Infinite trait levels are not supported")
            # Physical blanks stay unavailable, not a bottom-ranked level.
            # Their neutral input is 50 (scaled 0); their loss is masked.
            source_raw = players[self.raw_columns].to_numpy(dtype=float)
            for feature_index in raw_physical:
                missing = ~np.isfinite(levels[:, feature_index]) | ~np.isfinite(
                    source_raw[:, feature_index]
                )
                levels[missing, feature_index] = 50.0
                observed[:, feature_index + len(traits)] = (~missing).astype(np.float32)
            levels = np.nan_to_num(levels, nan=0.0)
            targets[:, len(traits):] = (np.clip(levels, 0, 100) - 50) / 50
        if not np.isfinite(targets).all():
            raise ValueError("Preprocessing produced non-finite feature values")
        return PreparedInputs(np.concatenate((targets, available), axis=1), targets, observed)

    def settings(self) -> dict:
        if self.experiment == "ae3b":
            return {
                "experiment": self.experiment,
                "features": self.columns,
                "masked_features": list(self.spec.masked),
                "raw_medians_all_goalkeepers": self.centers,
                "raw_iqrs_all_goalkeepers": self.scales,
                "raw_transform": "clip((value - training_goalkeeper_median) / training_goalkeeper_iqr, -3, 3) / 3; unmasked blanks zero-filled",
                "trait_transform": "(clip(value, 0, 100) - 50) / 50",
                "masked_missing": "raw global training-goalkeeper median, trait level 50, availability input 0; excluded from reconstruction loss",
            }
        return {
            "experiment": self.experiment,
            "features": self.columns,
            "physical_features": list(self.spec.masked),
            "raw_medians_all_outfield": self.centers,
            "raw_iqrs_all_outfield": self.scales,
            "raw_transform": "clip((zero_filled_value - training_outfield_median) / training_outfield_iqr, -3, 3) / 3",
            "trait_transform": "(clip(zero_filled_value, 0, 100) - 50) / 50",
            "physical_missing": "raw global training median, trait level 50; excluded from reconstruction loss",
        }
