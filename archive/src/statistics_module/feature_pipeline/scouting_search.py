"""Transparent tactical-trait and style-similarity scouting searches."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .trait_catalogue import TRAITS_BY_KEY, TACTICAL_PRESETS


@dataclass(frozen=True)
class TraitRule:
    """One coach-selected requirement used by tactical trait search."""

    trait: str
    direction: str
    weight: float = 1.0
    target_low: float | None = None
    target_high: float | None = None
    tolerance: float = 20.0


class ScoutingSearchEngine:
    """Search prepared scouting files without recalculating cohort levels."""

    def __init__(
        self,
        players: pd.DataFrame,
        season_players: pd.DataFrame,
        teams: pd.DataFrame,
    ) -> None:
        self.players = players.copy()
        self.season_players = season_players.copy()
        self.teams = teams.copy()
        self.embedding_columns = [
            column
            for column in self.players
            if column.startswith("embedding_style_")
        ]
        if not self.embedding_columns:
            raise ValueError("Player profiles do not contain style embeddings")

    @classmethod
    def from_directory(cls, processed_directory: Path) -> "ScoutingSearchEngine":
        """Load the three permanent data files required for recommendation."""
        paths = {
            "players": processed_directory / "player_trait_profiles.csv",
            "season_players": processed_directory / "player_season_team_traits.csv",
            "teams": processed_directory / "team_style_profiles.csv",
        }
        missing = [str(path) for path in paths.values() if not path.is_file()]
        if missing:
            raise ValueError(f"Missing prepared scouting files: {missing}")
        return cls(**{name: pd.read_csv(path) for name, path in paths.items()})

    def trait_search(
        self,
        position: str,
        rules: list[TraitRule],
        *,
        filters: dict[str, Any] | None = None,
        target_team_id: int | None = None,
        target_season_year: int | None = None,
        trait_weight: float = 0.75,
        team_weight: float = 0.25,
        limit: int = 30,
    ) -> pd.DataFrame:
        """Rank players by explicit trait rules and optional team environment."""
        position = _validate_position(position)
        _validate_rules(rules, position)
        full_cohort = self._position_cohort(position)
        matches, contributions = _trait_match(full_cohort, rules)
        full_cohort["trait_match_score"] = matches
        for name, values in contributions.items():
            full_cohort[name] = values

        team_fit = self._team_fit(
            position,
            target_team_id,
            target_season_year,
            rules=rules,
        )
        full_cohort = full_cohort.join(team_fit)
        full_cohort["overall_score"] = _combine_scores(
            full_cohort["trait_match_score"],
            full_cohort["team_fit_percentile"],
            trait_weight,
            team_weight,
        )
        full_cohort["team_fit_requested"] = target_team_id is not None and target_season_year is not None

        candidates = _apply_filters(full_cohort, filters or {})
        required = [f"trait_level_{rule.trait}" for rule in rules]
        candidates = candidates.dropna(subset=required)
        selected = _result_columns(candidates) + [
            "trait_match_score", "team_fit_cosine", "team_fit_percentile",
            "overall_score", "team_fit_requested",
        ]
        for rule in rules:
            selected.extend(
                [
                    f"raw_{rule.trait}",
                    f"trait_level_{rule.trait}",
                    f"match_{rule.trait}",
                ]
            )
        selected = list(dict.fromkeys(column for column in selected if column in candidates))
        return (
            candidates.nlargest(limit, "overall_score")[selected]
            .reset_index(drop=True)
            .rename_axis("rank")
        )

    def similar_player_search(
        self,
        player_id: int,
        *,
        filters: dict[str, Any] | None = None,
        target_team_id: int | None = None,
        target_season_year: int | None = None,
        similarity_weight: float = 0.75,
        team_weight: float = 0.25,
        limit: int = 30,
    ) -> pd.DataFrame:
        """Rank same-position players by style cosine and optional team fit."""
        reference_rows = self.players[self.players["player_id"].eq(player_id)]
        if reference_rows.empty:
            raise ValueError(f"Player {player_id} is not in player_trait_profiles.csv")
        reference = reference_rows.iloc[0]
        position = _validate_position(str(reference["player_position"]))
        full_cohort = self._position_cohort(position)

        reference_vector = reference[self.embedding_columns].to_numpy(float)
        vectors = full_cohort[self.embedding_columns].to_numpy(float)
        full_cohort["player_similarity_cosine"] = vectors @ reference_vector
        full_cohort["player_similarity_percentile"] = (
            full_cohort["player_similarity_cosine"].rank(method="average", pct=True) * 100
        )

        team_fit = self._team_fit(
            position,
            target_team_id,
            target_season_year,
            reference_vector=reference_vector,
        )
        full_cohort = full_cohort.join(team_fit)
        full_cohort["overall_score"] = _combine_scores(
            full_cohort["player_similarity_percentile"],
            full_cohort["team_fit_percentile"],
            similarity_weight,
            team_weight,
        )
        full_cohort["team_fit_requested"] = target_team_id is not None and target_season_year is not None
        candidates = _apply_filters(full_cohort, filters or {})
        candidates = candidates[candidates["player_id"].ne(player_id)]
        selected = _result_columns(candidates) + [
            "player_similarity_cosine", "player_similarity_percentile",
            "team_fit_cosine", "team_fit_percentile", "overall_score",
            "team_fit_requested",
        ]
        return (
            candidates.nlargest(limit, "overall_score")[selected]
            .reset_index(drop=True)
            .rename_axis("rank")
        )

    def _position_cohort(self, position: str) -> pd.DataFrame:
        cohort = self.players[
            self.players["player_position"].eq(position)
            & self.players["minutesPlayed"].ge(450)
            & self.players["profile_available"].fillna(False)
        ].copy()
        if cohort.empty:
            raise ValueError(f"No eligible {position} players are available")
        return cohort

    def _team_fit(
        self,
        position: str,
        target_team_id: int | None,
        target_season_year: int | None,
        *,
        rules: list[TraitRule] | None = None,
        reference_vector: np.ndarray | None = None,
    ) -> pd.DataFrame:
        empty = pd.DataFrame(
            {
                "team_fit_cosine": np.nan,
                "team_fit_percentile": np.nan,
            },
            index=self._position_cohort(position).index,
        )
        if target_team_id is None or target_season_year is None:
            return empty

        target = self.teams[
            self.teams["team_id"].eq(target_team_id)
            & self.teams["season_year"].eq(target_season_year)
            & self.teams["player_position"].eq(position)
            & self.teams["profile_available"].fillna(False)
        ]
        team_embedding_columns = [
            column for column in self.teams if column.startswith("embedding_style_")
        ]
        if target.empty or not team_embedding_columns:
            return empty

        target_vector = target.iloc[0][team_embedding_columns].to_numpy(float)
        if not np.isfinite(target_vector).all():
            return empty
        units = self.teams[
            self.teams["player_position"].eq(position)
            & self.teams["profile_available"].fillna(False)
        ].copy()
        units = units.dropna(subset=team_embedding_columns)
        if units.empty:
            return empty
        units["_unit_similarity"] = (
            units[team_embedding_columns].to_numpy(float) @ target_vector
        )
        units = units[
            ~(
                units["team_id"].eq(target_team_id)
                & units["season_year"].eq(target_season_year)
            )
        ].nlargest(15, "_unit_similarity")
        if len(units) < 3:
            return empty

        keys = units[["season_year", "team_id", "_unit_similarity"]]
        references = self.season_players.merge(
            keys,
            on=["season_year", "team_id"],
            how="inner",
            validate="many_to_one",
        )
        references = references[
            references["player_position"].eq(position)
            & references["minutesPlayed"].ge(900)
        ].dropna(subset=self.embedding_columns)
        if len(references) < 5:
            return empty

        if rules:
            relevance, _ = _trait_match(references, rules)
        elif reference_vector is not None:
            relevance = pd.Series(
                references[self.embedding_columns].to_numpy(float) @ reference_vector,
                index=references.index,
            )
        else:
            relevance = pd.Series(1.0, index=references.index)
        references = references.assign(_role_relevance=relevance)
        references = references[
            references["_role_relevance"].ge(references["_role_relevance"].median())
        ]
        if len(references) < 3:
            return empty

        recency_distance = (target_season_year - references["season_year"]).abs()
        recency_weight = 0.75**recency_distance
        weights = references["_unit_similarity"].clip(lower=0) * recency_weight
        if not weights.gt(0).any():
            return empty
        archetype = np.average(
            references[self.embedding_columns].to_numpy(float),
            axis=0,
            weights=weights,
        )
        length = np.linalg.norm(archetype)
        if not np.isfinite(length) or length == 0:
            return empty
        archetype /= length

        cohort = self._position_cohort(position)
        cosine = pd.Series(
            cohort[self.embedding_columns].to_numpy(float) @ archetype,
            index=cohort.index,
        )
        percentile = cosine.rank(method="average", pct=True) * 100
        return pd.DataFrame(
            {"team_fit_cosine": cosine, "team_fit_percentile": percentile},
            index=cohort.index,
        )


def preset_rules(name: str) -> list[TraitRule]:
    """Return editable rules for a named tactical preset."""
    if name not in TACTICAL_PRESETS:
        raise ValueError(f"Unknown preset: {name}")
    return [
        TraitRule(
            trait=trait,
            direction=str(settings["direction"]),
            weight=float(settings["weight"]),
        )
        for trait, settings in TACTICAL_PRESETS[name].items()
    ]


def explain_trait_candidate(
    row: pd.Series,
    rules: list[TraitRule],
) -> dict[str, list[str] | str]:
    """Build deterministic strengths, trade-offs, takeaway, and warnings."""
    ranked: list[tuple[float, TraitRule]] = []
    for rule in rules:
        match = row.get(f"match_{rule.trait}")
        if pd.notna(match):
            ranked.append((float(match) * rule.weight, rule))
    ranked.sort(reverse=True, key=lambda item: item[0])

    strengths = [
        _trait_statement(row, rule, positive=True)
        for _, rule in sorted(ranked, key=lambda item: float(row[f"match_{item[1].trait}"]), reverse=True)
        if float(row[f"match_{rule.trait}"]) >= 60
    ][:3]
    tradeoffs = [
        _trait_statement(row, rule, positive=False)
        for _, rule in sorted(ranked, key=lambda item: float(row[f"match_{item[1].trait}"]))
        if float(row[f"match_{rule.trait}"]) < 40
        and not (
            rule.direction == "lower" and row.get(f"raw_{rule.trait}") == 0
        )
    ][:2]
    labels = [
        TRAITS_BY_KEY[rule.trait].label
        for _, rule in sorted(ranked, key=lambda item: float(row[f"match_{item[1].trait}"]), reverse=True)[:2]
    ]
    takeaway = (
        f"Closest selected rules: {', '.join(labels) if labels else 'none available'}. "
        f"Trait match is {row.get('trait_match_score', float('nan')):.1f}/100"
    )
    if pd.notna(row.get("team_fit_percentile")):
        takeaway += f" and team-fit percentile is {row['team_fit_percentile']:.1f}."
    elif row.get("team_fit_requested", False):
        takeaway += ". Team fit was unavailable for this search."
    else:
        takeaway += ". Team fit was not requested."
    return {
        "strengths": strengths,
        "trade_offs": tradeoffs,
        "takeaway": takeaway,
        "warnings": _warnings(row, rules),
    }


def explain_similar_candidate(
    candidate: pd.Series,
    reference: pd.Series,
) -> dict[str, list[str] | str]:
    """Explain style-only similarity without implying equal player quality."""
    shared: list[tuple[float, str]] = []
    differences: list[tuple[float, str]] = []
    for trait in TRAITS_BY_KEY.values():
        if not trait.embedding:
            continue
        column = f"trait_level_{trait.key}"
        if column not in candidate or column not in reference:
            continue
        if pd.isna(candidate[column]) or pd.isna(reference[column]):
            continue
        difference = abs(float(candidate[column]) - float(reference[column]))
        salience = min(abs(float(candidate[column]) - 50), abs(float(reference[column]) - 50))
        if difference <= 10 and salience >= 10:
            shared.append((salience, trait.label))
        differences.append((difference, trait.label))
    shared.sort(reverse=True)
    differences.sort(reverse=True)
    return {
        "strengths": [
            f"Similar {label.lower()} level (within 10 trait-level points)."
            for _, label in shared
        ][:3],
        "trade_offs": [
            f"Different {label.lower()} level ({difference:.0f} trait-level points apart)."
            for difference, label in differences if difference >= 15
        ][:2],
        "takeaway": (
            f"Style-similarity percentile is "
            f"{candidate.get('player_similarity_percentile', float('nan')):.1f}. "
            "This compares playing behaviour, not overall player quality."
        ),
        "warnings": _warnings(candidate, []),
    }


def _trait_match(
    dataframe: pd.DataFrame,
    rules: list[TraitRule],
) -> tuple[pd.Series, dict[str, pd.Series]]:
    effective_weights = _effective_rule_weights(rules)
    weighted = pd.Series(0.0, index=dataframe.index)
    available_weight = pd.Series(0.0, index=dataframe.index)
    contributions: dict[str, pd.Series] = {}
    for rule, weight in zip(rules, effective_weights, strict=True):
        level = pd.to_numeric(
            dataframe.get(f"trait_level_{rule.trait}"), errors="coerce"
        )
        if rule.direction == "higher":
            match = level
        elif rule.direction == "lower":
            match = 100 - level
        else:
            low = 40 if rule.target_low is None else rule.target_low
            high = 60 if rule.target_high is None else rule.target_high
            distance = pd.concat([low - level, level - high], axis="columns").max(axis=1).clip(lower=0)
            match = (100 - 100 * distance / max(rule.tolerance, 1)).clip(0, 100)
        contributions[f"match_{rule.trait}"] = match
        valid = match.notna()
        weighted = weighted.add(match.fillna(0) * weight)
        available_weight = available_weight.add(valid.astype(float) * weight)
    return weighted.div(available_weight.replace(0, np.nan)), contributions


def _effective_rule_weights(rules: list[TraitRule]) -> list[float]:
    groups: dict[str, list[int]] = {}
    for index, rule in enumerate(rules):
        group = TRAITS_BY_KEY[rule.trait].redundancy_group
        groups.setdefault(group, []).append(index)
    output = [float(rule.weight) for rule in rules]
    for indices in groups.values():
        total = sum(output[index] for index in indices)
        cap = max(output[index] for index in indices)
        if total > cap and total > 0:
            for index in indices:
                output[index] = output[index] * cap / total
    return output


def _combine_scores(
    primary: pd.Series,
    team: pd.Series,
    primary_weight: float,
    team_weight: float,
) -> pd.Series:
    if primary_weight < 0 or team_weight < 0 or primary_weight + team_weight <= 0:
        raise ValueError("Search weights must be non-negative and cannot both be zero")
    total = primary_weight + team_weight
    primary_weight /= total
    team_weight /= total
    combined = primary_weight * primary + team_weight * team
    return combined.where(team.notna(), primary)


def _apply_filters(dataframe: pd.DataFrame, filters: dict[str, Any]) -> pd.DataFrame:
    result = dataframe.copy()
    if minimum := filters.get("minimum_minutes"):
        result = result[result["minutesPlayed"].ge(float(minimum))]
    if maximum_age := filters.get("maximum_age"):
        reference_date = pd.Timestamp(filters.get("age_reference_date", date.today()))
        birth = pd.to_datetime(result["player_date_of_birth"], errors="coerce", utc=True).dt.tz_localize(None)
        age = (reference_date - birth).dt.days / 365.2425
        result = result[age.le(float(maximum_age))]
    if minimum_age := filters.get("minimum_age"):
        reference_date = pd.Timestamp(filters.get("age_reference_date", date.today()))
        birth = pd.to_datetime(result["player_date_of_birth"], errors="coerce", utc=True).dt.tz_localize(None)
        age = (reference_date - birth).dt.days / 365.2425
        result = result[age.ge(float(minimum_age))]
    if foot := filters.get("preferred_foot"):
        result = result[result["player_preferred_foot"].str.casefold().eq(str(foot).casefold())]
    if maximum_value := filters.get("maximum_market_value"):
        result = result[pd.to_numeric(result["player_market_value"], errors="coerce").le(float(maximum_value))]
    if competitions := filters.get("competitions"):
        matches = pd.Series(False, index=result.index)
        for competition in competitions:
            matches |= result["competition"].str.contains(
                str(competition), case=False, na=False, regex=False
            )
        result = result[matches]
    if exclude_team := filters.get("exclude_team_id"):
        result = result[result["team_id"].ne(int(exclude_team))]
    return result


def _validate_rules(rules: list[TraitRule], position: str) -> None:
    if not rules:
        raise ValueError("At least one trait rule is required")
    for rule in rules:
        if rule.trait not in TRAITS_BY_KEY:
            raise ValueError(f"Unknown trait: {rule.trait}")
        definition = TRAITS_BY_KEY[rule.trait]
        if not definition.searchable:
            raise ValueError(f"Trait is display-only: {rule.trait}")
        if position not in definition.positions:
            raise ValueError(f"{rule.trait} does not apply to position {position}")
        if rule.direction not in {"higher", "lower", "range"}:
            raise ValueError(f"Invalid direction for {rule.trait}: {rule.direction}")
        if rule.weight <= 0:
            raise ValueError("Trait weights must be positive")
        if rule.direction == "range" and (
            rule.target_low is None or rule.target_high is None
            or not 0 <= rule.target_low <= rule.target_high <= 100
            or rule.tolerance <= 0
        ):
            raise ValueError(f"Range for {rule.trait} needs 0 <= low <= high <= 100 and positive tolerance")


def _validate_position(position: str) -> str:
    position = position.upper()
    if position not in {"G", "D", "M", "F"}:
        raise ValueError("Position must be G, D, M, or F")
    return position


def _result_columns(dataframe: pd.DataFrame) -> list[str]:
    desired = [
        "player_id", "player_name", "team_id", "team_name", "player_position",
        "player_date_of_birth", "player_preferred_foot", "player_country_name",
        "minutesPlayed", "appearances", "seasons_aggregated", "teams_represented",
    ]
    return [column for column in desired if column in dataframe]


def _trait_statement(row: pd.Series, rule: TraitRule, *, positive: bool) -> str:
    definition = TRAITS_BY_KEY[rule.trait]
    raw = row.get(f"raw_{rule.trait}")
    level = row.get(f"trait_level_{rule.trait}")
    match = row.get(f"match_{rule.trait}")
    prefix = "Strong" if positive else "Trade-off in"
    return (
        f"{prefix} {definition.label.lower()}: raw {raw:.3f}, "
        f"position level {level:.1f}, rule match {match:.1f}."
    )


def _warnings(row: pd.Series, rules: list[TraitRule]) -> list[str]:
    warnings: list[str] = []
    minutes = row.get("minutesPlayed")
    if pd.notna(minutes) and float(minutes) < 900:
        warnings.append(f"Profile contains only {float(minutes):.0f} weighted minutes.")
    teams = str(row.get("teams_represented", ""))
    if teams and "," in teams:
        warnings.append("Player represented multiple teams in the selected seasons.")
    for rule in rules:
        definition = TRAITS_BY_KEY[rule.trait]
        sample = row.get(definition.sample_column)
        if pd.notna(sample) and float(sample) < definition.minimum_opportunities:
            warnings.append(
                f"{definition.label} is based on {float(sample):.0f} "
                f"{definition.sample_column} opportunities."
            )
        if pd.isna(row.get(f"raw_{rule.trait}")):
            warnings.append(f"{definition.label} is unavailable.")
    if row.get("team_fit_requested", False) and pd.isna(row.get("team_fit_percentile")):
        warnings.append("Team fit was unavailable and did not affect the ranking.")
    return list(dict.fromkeys(warnings))
