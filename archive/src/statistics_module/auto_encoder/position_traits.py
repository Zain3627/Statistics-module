"""Train-only, position-relative trait levels for the AE0b player trial."""

import pandas as pd

from .features import POSITIONS, TRAITS
from .global_traits import GlobalTraitLevels


class PositionTraitLevels:
    """Fit the existing shrinkage/level formula independently within D/M/F."""

    def __init__(self) -> None:
        self.models: dict[str, GlobalTraitLevels] = {}

    def fit(self, training: pd.DataFrame) -> "PositionTraitLevels":
        if training.empty or not training["player_position"].isin(POSITIONS).all():
            raise ValueError("AE0b needs training outfield players with known positions")
        self.models = {
            position: GlobalTraitLevels().fit(training.loc[training.player_position.eq(position)])
            for position in POSITIONS
        }
        return self

    def transform(self, players: pd.DataFrame) -> pd.DataFrame:
        if set(self.models) != set(POSITIONS):
            raise ValueError("Fit position trait levels before transforming")
        result = pd.DataFrame(index=players.index, columns=[f"trait_level_{name}" for name in TRAITS], dtype=float)
        for position, model in self.models.items():
            subset = players.loc[players.player_position.eq(position)]
            if not subset.empty:
                result.loc[subset.index] = model.transform(subset)
        if not players.player_position.isin(POSITIONS).all():
            raise ValueError("Unexpected position in AE0b profile")
        return result

    def settings(self) -> dict:
        return {
            "scope": "training players separately by D, M, F; no validation/test players",
            "method": "same opportunity shrinkage and median/IQR trait-level formula as AE3, fitted per position",
            "positions": {position: model.settings()["parameters"] for position, model in self.models.items()},
        }
