"""Training-only position-specific median/IQR scaler for AE0a and AE0b."""

import numpy as np
import pandas as pd

from .features import PHYSICAL, POSITIONS, TRAITS, feature_columns
from .preprocessing import PreparedInputs


class PositionProfilePreprocessor:
    def __init__(self, experiment: str) -> None:
        if experiment not in {"ae0a", "ae0b"}:
            raise ValueError("Position scaler is only for AE0a/AE0b")
        self.experiment = experiment
        self.columns = feature_columns(experiment)
        self.raw_columns = feature_columns("ae0a")
        self.centers: dict[str, np.ndarray] = {}
        self.scales: dict[str, np.ndarray] = {}

    def fit(self, training: pd.DataFrame) -> "PositionProfilePreprocessor":
        if training.empty or not training.player_position.isin(POSITIONS).all():
            raise ValueError("AE0 needs nonempty training data with outfield positions")
        for position in POSITIONS:
            cohort = training.loc[training.player_position.eq(position), self.raw_columns]
            if cohort.empty:
                raise ValueError(f"No training players in position {position}")
            numeric = cohort.apply(pd.to_numeric, errors="coerce")
            if np.isinf(numeric.to_numpy(dtype=float)).any():
                raise ValueError("Infinite raw features are not supported")
            median = numeric.median().fillna(0)
            iqr = (numeric.quantile(.75) - numeric.quantile(.25)).fillna(0)
            self.centers[position] = median.to_numpy(dtype=float)
            self.scales[position] = iqr.where(iqr.gt(0), 1.0).to_numpy(dtype=float)
        return self

    def transform(self, players: pd.DataFrame) -> PreparedInputs:
        if set(self.centers) != set(POSITIONS):
            raise ValueError("Fit AE0 position scaler before transforming")
        if not set(self.columns).issubset(players.columns):
            raise ValueError("Profiles lack AE0 feature columns")
        if not players.player_position.isin(POSITIONS).all():
            raise ValueError("Unexpected position in AE0 profile")
        n = len(players)
        targets = np.zeros((n, len(self.columns)), dtype=np.float32)
        observed = np.zeros_like(targets)
        availability = np.zeros((n, len(PHYSICAL)), dtype=np.float32)
        raw = players[self.raw_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        if np.isinf(raw).any():
            raise ValueError("Infinite raw features are not supported")
        for position in POSITIONS:
            indices = np.flatnonzero(players.player_position.to_numpy() == position)
            center, scale = self.centers[position], self.scales[position]
            mask = np.isfinite(raw[indices])
            observed[indices, :len(TRAITS)] = mask.astype(np.float32)
            availability[indices] = mask[:, [TRAITS.index(name) for name in PHYSICAL]]
            filled = np.where(mask, raw[indices], center)
            targets[indices, :len(TRAITS)] = np.clip((filled - center) / scale, -3, 3) / 3
        if self.experiment == "ae0b":
            levels = players[self.columns[len(TRAITS):]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
            if np.isinf(levels).any():
                raise ValueError("Infinite trait levels are not supported")
            valid = np.isfinite(levels) & np.isfinite(raw)
            observed[:, len(TRAITS):] = valid.astype(np.float32)
            targets[:, len(TRAITS):] = (np.clip(np.where(valid, levels, 50), 0, 100) - 50) / 50
        if not np.isfinite(targets).all():
            raise ValueError("AE0 preprocessing produced non-finite targets")
        return PreparedInputs(np.concatenate((targets, availability), axis=1), targets, observed)

    def settings(self) -> dict:
        return {
            "experiment": self.experiment,
            "features": self.columns,
            "scope": "train-only D/M/F medians and IQRs; never pooled globally",
            "raw_medians_by_position": {key: value.tolist() for key, value in self.centers.items()},
            "raw_iqrs_by_position": {key: value.tolist() for key, value in self.scales.items()},
            "raw_transform": "clip((observed_raw - training_position_median) / training_position_iqr, -3, 3) / 3",
            "missing": "all missing raw/trait targets masked; raw input imputed with training-position median; missing trait input neutral 50; three physical availability indicators",
            "trait_transform": "(clip(position-relative level, 0, 100) - 50) / 50" if self.experiment == "ae0b" else "none",
        }
