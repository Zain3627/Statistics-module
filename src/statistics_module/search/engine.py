"""Coach trait search: one position, any traits, 1–5 weights, ranked players with insights."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from statistics_module.search.catalogue import (
    EXTRA_RISKS, PHYSICAL_TRAITS, POSITION_NAMES, POSITIONS, SAMPLE_WORDS, SEARCHABLE_BY_KEY, format_value,
    hidden_risks_for, is_ratio, is_style, traits_for_position,
)
from statistics_module.search.data import DEFAULT_DIRECTORY, SearchData, load_search_data
from statistics_module.search.insights import SearchContext, player_insights, search_notes
from statistics_module.search.levels import VIEWS, percentile, percentile_at_or_below, score_from_level, trait_levels

AGE_REFERENCE_DATE = "2026-06-30"
METADATA_FILTERS = ("min_age", "max_age", "max_value", "foot", "min_height")


@dataclass(frozen=True)
class Rule:
    """One selected trait. ``end`` ("high"/"low") is required for style traits only."""

    trait: str
    weight: int = 1
    end: str | None = None


@dataclass
class Filters:
    leagues: list[str] | None = None
    min_age: float | None = None
    max_age: float | None = None
    max_value: float | None = None
    foot: str | None = None
    min_minutes: float | None = None
    min_height: float | None = None
    exclude_team_id: str | int | None = None
    age_reference_date: str = AGE_REFERENCE_DATE


@dataclass
class SearchResult:
    table: pd.DataFrame                       # ranked players, one row each
    players: list[dict[str, Any]]             # JSON-ready records with breakdown and insights
    removed: dict[str, int]                   # reason -> number of players removed
    notes: list[str]                          # once-per-search notes and limitations
    rules: list[dict[str, Any]] = field(default_factory=list)


class TraitSearch:
    def __init__(self, data: SearchData) -> None:
        self.data = data
        self._context_cache: dict[tuple[str, str], SearchContext] = {}

    @classmethod
    def from_directory(cls, directory: Path = DEFAULT_DIRECTORY) -> "TraitSearch":
        return cls(load_search_data(directory))

    def search(self, position: str, rules: list[Rule], *, view: str = "all",
               filters: Filters | None = None, limit: int | None = 30) -> SearchResult:
        position = position.upper()
        resolved = validate_rules(position, rules)
        if view not in VIEWS:
            raise ValueError(f"View must be one of {VIEWS}")
        pool = self.data.players[self.data.players.player_position.eq(position)].copy()
        if pool.empty:
            raise ValueError(f"No {position} players available")

        total_weight = sum(rule.weight for rule, _ in resolved)
        flat_traits: list[str] = []
        missing = pd.Series(False, index=pool.index)
        reasons: Counter[str] = Counter()
        pool["score"] = 0.0
        for rule, direction in resolved:
            key = rule.trait
            chosen = trait_levels(pool, key, view)
            other = trait_levels(pool, key, "own" if view == "all" else "all")
            all_levels, own_levels = (chosen, other) if view == "all" else (other, chosen)
            if chosen.flat:
                flat_traits.append(key)
            score = score_from_level(chosen.level, direction)
            pool[f"score_{key}"] = score
            pool[f"pct_all_{key}"] = percentile(score_from_level(all_levels.level, direction))
            pool[f"pct_league_{key}"] = percentile(score_from_level(own_levels.level, direction), pool.competition)
            new_missing = score.isna() & ~missing
            for index in pool.index[new_missing]:
                reasons[missing_reason(pool.loc[index], key, self.data.physical_unavailable)] += 1
            missing |= score.isna()
            pool["score"] += score.fillna(0) * rule.weight / total_weight

        ranked = pool[~missing].copy()
        ranked["score_percentile"] = percentile(ranked["score"])
        ranked, filter_removed = apply_filters(ranked, filters or Filters())
        reasons.update(filter_removed)

        top_rule = max(resolved, key=lambda item: item[0].weight)
        tie = pd.to_numeric(ranked[f"raw_{top_rule[0].trait}"], errors="coerce")
        ranked["_tie"] = tie if top_rule[1] == "higher" else -tie
        ranked = ranked.sort_values(["score", "_tie", "minutesPlayed", "player_id"],
                                    ascending=[False, False, False, True]).drop(columns="_tie")
        if limit is not None:
            ranked = ranked.head(limit)
        ranked.insert(0, "rank", range(1, len(ranked) + 1))

        base = self._context(position, view, pool)
        chosen = {rule.trait for rule, _ in resolved}
        context = SearchContext(position, view, risks={k: v for k, v in base.risks.items() if k not in chosen},
                                extra=base.extra, others=base.others, links=base.links)
        records = [player_record(row, resolved, total_weight, context) for _, row in ranked.iterrows()]
        table = summary_table(ranked, resolved)
        rule_info = [dict(trait=r.trait, label=SEARCHABLE_BY_KEY[r.trait].label, direction=d, weight=r.weight,
                          share=round(100 * r.weight / total_weight, 1)) for r, d in resolved]
        notes = search_notes(position, [r for r, _ in resolved], flat_traits, view)
        return SearchResult(table, records, dict(reasons), notes, rule_info)

    def _context(self, position: str, view: str, pool: pd.DataFrame) -> SearchContext:
        """Percentiles that depend only on position and view (cached between searches)."""
        key = (position, view)
        if key not in self._context_cache:
            self._context_cache[key] = build_context(pool, position, view,
                                                     self.data.links.get(position, {}))
        return self._context_cache[key]


def validate_rules(position: str, rules: list[Rule]) -> list[tuple[Rule, str]]:
    """Return (rule, direction) pairs; direction is "higher" (more is wanted) or "lower"."""
    if position not in POSITIONS:
        raise ValueError("Position must be G, D, M or F")
    if not rules:
        raise ValueError("Choose at least one trait")
    keys = [rule.trait for rule in rules]
    if len(keys) != len(set(keys)):
        raise ValueError("Each trait can be chosen once")
    resolved = []
    for rule in rules:
        trait = SEARCHABLE_BY_KEY.get(rule.trait)
        if trait is None:
            raise ValueError(f"{rule.trait} is not a searchable trait")
        if position not in trait.positions:
            raise ValueError(f"{trait.label} does not apply to {POSITION_NAMES[position]}")
        if not isinstance(rule.weight, (int, np.integer)) or isinstance(rule.weight, bool) or not 1 <= rule.weight <= 5:
            raise ValueError(f"Weight for {trait.label} must be a whole number from 1 to 5")
        if is_style(trait):
            if rule.end not in {"high", "low"}:
                raise ValueError(f"{trait.label} is a style trait: choose the high or low end")
            direction = "higher" if rule.end == "high" else "lower"
        else:
            if rule.end is not None:
                expected = "high" if trait.default_direction == "higher" else "low"
                if rule.end != expected:
                    raise ValueError(f"{trait.label} has a fixed direction ({trait.default_direction} is better)")
            direction = trait.default_direction
        resolved.append((rule, direction))
    return resolved


def missing_reason(row: pd.Series, key: str, physical_unavailable: set[str]) -> str:
    trait = SEARCHABLE_BY_KEY[key]
    if key in PHYSICAL_TRAITS and row.competition in physical_unavailable:
        return f"{trait.label}: physical data unavailable in {row.competition}"
    if is_ratio(trait):
        attempts = pd.to_numeric(row.get(trait.sample_column), errors="coerce")
        if pd.notna(attempts) and attempts == 0:
            return f"{trait.label}: no {SAMPLE_WORDS.get(trait.sample_column, trait.sample_column)}"
    return f"{trait.label}: no data"


def _age(dataframe: pd.DataFrame, reference: str) -> pd.Series:
    birth = pd.to_datetime(dataframe.player_date_of_birth, errors="coerce", utc=True).dt.tz_localize(None)
    return (pd.Timestamp(reference) - birth).dt.days / 365.25


def apply_filters(ranked: pd.DataFrame, filters: Filters) -> tuple[pd.DataFrame, Counter[str]]:
    """Filters run after scoring, so scores and percentiles don't depend on them."""
    removed: Counter[str] = Counter()

    def keep(mask: pd.Series, reason: str) -> None:
        nonlocal ranked
        mask = mask.fillna(False)
        if (~mask).sum():
            removed[reason] += int((~mask).sum())
        ranked = ranked[mask]

    if any(getattr(filters, name) is not None for name in METADATA_FILTERS):
        keep(ranked.player_date_of_birth.notna() | ranked.player_market_value.notna()
             | ranked.player_preferred_foot.notna() | ranked.player_height_cm.notna(),
             "filter: personal information unknown")
    if filters.leagues:
        keep(ranked.competition.isin(filters.leagues), "filter: league")
    if filters.min_minutes is not None:
        keep(ranked.minutesPlayed.ge(filters.min_minutes), "filter: minutes")
    if filters.min_age is not None or filters.max_age is not None:
        age = _age(ranked, filters.age_reference_date)
        mask = age.notna()
        if filters.min_age is not None:
            mask &= age.ge(filters.min_age)
        if filters.max_age is not None:
            mask &= age.le(filters.max_age)
        keep(mask, "filter: age")
    if filters.max_value is not None:
        value = pd.to_numeric(ranked.player_market_value, errors="coerce")
        keep(value.le(filters.max_value), "filter: market value")
    if filters.foot:
        foot = ranked.player_preferred_foot.astype("string").str.casefold()
        keep(foot.eq(filters.foot.casefold()) | foot.eq("both"), "filter: preferred foot")
    if filters.min_height is not None:
        keep(pd.to_numeric(ranked.player_height_cm, errors="coerce").ge(filters.min_height), "filter: height")
    if filters.exclude_team_id is not None:
        keep(ranked.team_id.astype(str).ne(str(filters.exclude_team_id)), "filter: excluded team")
    return ranked, removed


def build_context(pool: pd.DataFrame, position: str, view: str,
                  links: dict[str, dict[str, float]]) -> SearchContext:
    groups = pool.competition if view == "own" else None
    risks, extra, others = {}, {}, {}
    risk_keys = set(hidden_risks_for(position))
    for key in risk_keys:
        if f"raw_{key}" in pool and f"trait_level_{key}" in pool:
            risks[key] = percentile(trait_levels(pool, key, view).level)  # level is bad when high
    for risk in EXTRA_RISKS:
        column = f"extra_{risk.key}"
        if position in risk.positions and column in pool:
            values = pd.to_numeric(pool[column], errors="coerce")
            extra[risk.key] = percentile(values if risk.bad_when == "high" else -values)
    for trait in traits_for_position(position):
        if (is_style(trait) or trait.key in risk_keys or f"raw_{trait.key}" not in pool
                or f"trait_level_{trait.key}" not in pool):
            continue
        score = score_from_level(trait_levels(pool, trait.key, view).level, trait.default_direction)
        others[trait.key] = (percentile(score, groups), percentile_at_or_below(score, groups))
    return SearchContext(position, view, risks=risks, extra=extra, others=others, links=links)


def player_record(row: pd.Series, resolved: list[tuple[Rule, str]], total_weight: int,
                  context: SearchContext) -> dict[str, Any]:
    breakdown = []
    for rule, direction in resolved:
        trait = SEARCHABLE_BY_KEY[rule.trait]
        raw = float(pd.to_numeric(row[f"raw_{rule.trait}"], errors="coerce"))
        share = rule.weight / total_weight
        score = float(row[f"score_{rule.trait}"])
        attempts = pd.to_numeric(row.get(trait.sample_column), errors="coerce") if is_ratio(trait) else None
        breakdown.append(dict(
            trait=rule.trait, label=trait.label, direction=direction, value=raw,
            value_text=format_value(trait, raw), score=round(score, 1), share=round(100 * share, 1),
            points=round(share * score, 1), pct_all=round(float(row[f"pct_all_{rule.trait}"]), 1),
            pct_league=round(float(row[f"pct_league_{rule.trait}"]), 1),
            attempts=None if attempts is None or pd.isna(attempts) else int(attempts),
        ))
    record = dict(
        rank=int(row["rank"]), player_id=int(row.player_id), player_name=row.player_name,
        team_name=row.team_name, team_id=str(row.team_id), competition=row.competition,
        minutes=int(row.minutesPlayed), score=round(float(row.score), 1),
        score_percentile=round(float(row.score_percentile), 1), breakdown=breakdown,
    )
    record.update(player_insights(row, breakdown, resolved, context))
    return record


def summary_table(ranked: pd.DataFrame, resolved: list[tuple[Rule, str]]) -> pd.DataFrame:
    table = ranked[["rank", "player_id", "player_name", "team_name", "competition", "minutesPlayed"]].copy()
    table["score"] = ranked["score"].round(1)
    for rule, _ in resolved:
        trait = SEARCHABLE_BY_KEY[rule.trait]
        table[trait.label] = [format_value(trait, float(v)) for v in pd.to_numeric(ranked[f"raw_{rule.trait}"])]
    return table.reset_index(drop=True)
