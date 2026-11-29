"""Reference levels for one position: all-league or own-league, with the flat-trait fallback.

A trait is "flat" in a group when every player there has the same level (most
players have a zero count, so the robust scale has no spread). Its level is then
replaced by the tie-aware percentile of the raw value, so a weight on it counts.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from statistics_module.search.data import pooled_level

VIEWS = ("all", "own")


@dataclass
class TraitLevels:
    level: pd.Series        # 0–100, higher = more of the trait (NaN when undefined)
    flat: bool              # the fallback was used in at least one group


def raw_percentile(values: pd.Series) -> pd.Series:
    return values.rank(method="average", pct=True) * 100


def _with_flat_fallback(level: pd.Series, raw: pd.Series) -> tuple[pd.Series, bool]:
    if level.dropna().nunique() <= 1 and raw.dropna().nunique() > 1:
        return raw_percentile(raw).where(raw.notna()), True
    return level, False


def trait_levels(pool: pd.DataFrame, key: str, view: str) -> TraitLevels:
    """Levels for one trait over one position's players (``pool`` holds a single position)."""
    if view not in VIEWS:
        raise ValueError(f"View must be one of {VIEWS}")
    raw = pd.to_numeric(pool[f"raw_{key}"], errors="coerce")
    if view == "all":
        level, flat = _with_flat_fallback(pd.to_numeric(pool[f"trait_level_{key}"], errors="coerce"), raw)
        return TraitLevels(level.where(raw.notna()), flat)

    level = pooled_level(pool, key, ("competition",))
    parts, any_flat = [], False
    for _, index in pool.groupby("competition").groups.items():
        part, flat = _with_flat_fallback(level.loc[index], raw.loc[index])
        parts.append(part)
        any_flat |= flat
    level = pd.concat(parts).reindex(pool.index)
    return TraitLevels(level.where(raw.notna()), any_flat)


def score_from_level(level: pd.Series, direction: str) -> pd.Series:
    """0–100 trait score: 100 means exactly what the coach asked for."""
    return level if direction == "higher" else 100 - level


def _share_below(values: pd.Series) -> pd.Series:
    counts = values.notna().sum()
    return (values.rank(method="min") - 1) / max(counts, 1) * 100


def percentile(values: pd.Series, groups: pd.Series | None = None) -> pd.Series:
    """'Better than X%': share of the pool (or of each group) with a strictly lower value."""
    if groups is None:
        return _share_below(values)
    return values.groupby(groups).transform(_share_below)


def _share_at_or_below(values: pd.Series) -> pd.Series:
    counts = values.notna().sum()
    return values.rank(method="max") / max(counts, 1) * 100


def percentile_at_or_below(values: pd.Series, groups: pd.Series | None = None) -> pd.Series:
    """Share of the pool (or each group) with a value at or below this one; ties count fully."""
    if groups is None:
        return _share_at_or_below(values)
    return values.groupby(groups).transform(_share_at_or_below)
