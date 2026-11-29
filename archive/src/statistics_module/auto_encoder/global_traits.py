"""AE3: original trait-level formula fitted on one global outfield cohort.

The raw features and opportunity evidence are already in player_trait_profiles;
recompute shrinkage and robust scaling using only the training outfield players.
The upstream profile CSV and its position-relative levels remain unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from statistics_module.feature_pipeline.trait_catalogue import TRAITS_BY_KEY

from .features import TRAITS


class GlobalTraitLevels:
    def __init__(self, traits: tuple[str, ...] = TRAITS, scope: str = "all eligible outfield positions; training players only"):
        self.traits = traits
        self.scope = scope
        self.parameters: dict[str, dict] = {}

    def required_columns(self) -> set[str]:
        return {f"raw_{name}" for name in self.traits} | {
            TRAITS_BY_KEY[name].sample_column for name in self.traits
        }

    @staticmethod
    def _adjusted(frame: pd.DataFrame, name: str, median: float, prior: float) -> pd.Series:
        raw = pd.to_numeric(frame[f"raw_{name}"], errors="coerce")
        sample = pd.to_numeric(frame[TRAITS_BY_KEY[name].sample_column], errors="coerce").clip(lower=0)
        weight = sample / (sample + prior)
        return (weight * raw + (1 - weight) * median).where(raw.notna())

    def fit(self, training: pd.DataFrame) -> "GlobalTraitLevels":
        missing = self.required_columns() - set(training.columns)
        if training.empty or missing:
            raise ValueError(f"AE3 requires nonempty training profiles with evidence columns: {sorted(missing)}")
        self.parameters = {}
        for name in self.traits:
            raw = pd.to_numeric(training[f"raw_{name}"], errors="coerce")
            sample = pd.to_numeric(training[TRAITS_BY_KEY[name].sample_column], errors="coerce").clip(lower=0)
            usable = sample.where(raw.notna() & sample.gt(0)).dropna()
            # Matches _shrink_to_cohort: cohort median and Q25 of positive
            # opportunities for rows with an available raw measurement.
            prior = float(usable.quantile(0.25)) if not usable.empty else float("nan")
            median = float(raw.median()) if raw.notna().any() else float("nan")
            adjusted = self._adjusted(training, name, median, prior)
            valid = adjusted.dropna()
            center = float(valid.median()) if not valid.empty else float("nan")
            iqr = float(valid.quantile(0.75) - valid.quantile(0.25)) if not valid.empty else float("nan")
            if not np.isfinite(iqr) or iqr == 0:
                iqr = float(1.4826 * (valid - center).abs().median()) if not valid.empty else float("nan")
            self.parameters[name] = {
                "sample_column": TRAITS_BY_KEY[name].sample_column,
                "raw_median": median,
                "opportunity_prior_q25": prior,
                "adjusted_median": center,
                "adjusted_scale": iqr if np.isfinite(iqr) and iqr != 0 else 0.0,
            }
        return self

    def transform(self, players: pd.DataFrame) -> pd.DataFrame:
        if len(self.parameters) != len(self.traits):
            raise ValueError("Fit global trait levels before transforming")
        missing = self.required_columns() - set(players.columns)
        if missing:
            raise ValueError(f"Missing AE3 evidence columns: {sorted(missing)}")
        output = pd.DataFrame(index=players.index)
        for name, params in self.parameters.items():
            adjusted = self._adjusted(
                players, name, params["raw_median"], params["opportunity_prior_q25"]
            )
            scale = params["adjusted_scale"]
            robust = (adjusted - params["adjusted_median"]) / scale if scale else adjusted.where(adjusted.isna(), 0.0)
            output[f"trait_level_{name}"] = 50 + 50 * np.tanh(robust.clip(-3, 3))
        return output

    def settings(self) -> dict:
        return {
            "scope": self.scope,
            "method": "raw cohort median shrinkage with global positive-opportunity Q25 prior; robust adjusted median/IQR (MAD fallback); clip robust score to +/-3; 50+50*tanh(score)",
            "parameters": self.parameters,
        }
