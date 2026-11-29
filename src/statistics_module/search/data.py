"""Load and prepare data for trait search (load-time operations 1–5).

Ported from archive/src/statistics_module/trait_search/data.py. `load_search_data` reads
the final 2025 files in tests/2025_AE_tests/; `statistics_module.search.supabase` builds
the same player table from the scouting tables in Supabase.

Inputs are read only and never overwritten:
- final_trial_player_embeddings.csv: cohort and metadata (embedding columns dropped)
- player_trait_profiles.csv: raw_*, pooled trait_level_* and attempt counts
- team_league_embedding_data.csv: team style profiles and matches played
- player_prepared.csv: raw counts for the extra risks (errors leading to a goal, red cards, duels lost)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from statistics_module.scouting.traits import robust_scale, shrink_to_cohort

from statistics_module.search.catalogue import ALL_BY_KEY, PHYSICAL_COVERAGE_THRESHOLD, PHYSICAL_TRAITS, SEARCHABLE, TEAM_STYLES

DEFAULT_DIRECTORY = Path(__file__).resolve().parents[3] / "tests" / "2025_AE_tests"
COHORT_FILE = "final_trial_player_embeddings.csv"
PROFILE_FILE = "player_trait_profiles.csv"
TEAM_FILE = "team_league_embedding_data.csv"
PREPARED_FILE = "player_prepared.csv"
PREPARED_COUNTS = ["errorLeadToGoal", "redCards", "aerialLost", "duelLost"]
MIN_LINK_PAIRS = 30
ZERO_SHOT_TRAITS = ("expected_goals_per90", "goals_minus_xg_per90")


@dataclass
class SearchData:
    """Prepared players plus the leagues whose physical data is unavailable."""

    players: pd.DataFrame
    physical_unavailable: set[str] = field(default_factory=set)
    # position -> trait key -> style key -> Spearman rho (player raw trait vs team style percentile)
    links: dict[str, dict[str, dict[str, float]]] = field(default_factory=dict)


def load_search_data(directory: Path = DEFAULT_DIRECTORY) -> SearchData:
    cohort = pd.read_csv(directory / COHORT_FILE)
    profiles = pd.read_csv(directory / PROFILE_FILE)
    teams = pd.read_csv(directory / TEAM_FILE, dtype={"entity_id": str})
    prepared = pd.read_csv(directory / PREPARED_FILE, usecols=["player_id", *PREPARED_COUNTS])
    return prepare_search_data(cohort, profiles, teams, prepared)


def prepare_search_data(cohort: pd.DataFrame, profiles: pd.DataFrame, teams: pd.DataFrame | None = None,
                        prepared: pd.DataFrame | None = None) -> SearchData:
    players = join_cohort_and_profiles(cohort, profiles)
    players = fix_zero_shot_players(players)
    unavailable = physical_unavailable_leagues(players)
    players = add_extra_risk_columns(players, prepared)
    players = add_team_styles(players, teams).reset_index(drop=True)
    return SearchData(players=players, physical_unavailable=unavailable, links=style_links(players))


def join_cohort_and_profiles(cohort: pd.DataFrame, profiles: pd.DataFrame) -> pd.DataFrame:
    """Operations 1–2: metadata from the cohort file, traits from the profiles, strictly one-to-one."""
    cohort = cohort.drop(columns=[c for c in cohort if c.startswith("embedding_") or c == "player_model"])
    if set(cohort.player_id) != set(profiles.player_id) or len(cohort) != len(profiles):
        raise ValueError("Cohort and trait profiles must contain exactly the same players")
    samples = {trait.sample_column for trait in ALL_BY_KEY.values()} - {"minutesPlayed"}
    keep = ["player_id"] + [c for c in profiles if c.startswith(("raw_", "trait_level_")) or c in samples]
    joined = cohort.merge(profiles[keep], on="player_id", how="inner", validate="one_to_one")
    if len(joined) != len(cohort):
        raise ValueError("Cohort and trait profiles did not join one-to-one")
    joined["minutesPlayed"] = pd.to_numeric(joined["minutesPlayed"], errors="coerce")
    return joined


def fix_zero_shot_players(players: pd.DataFrame) -> pd.DataFrame:
    """Operation 3: no shots means 0 xG (and 0 goals − xG); recompute those two pooled levels."""
    players = players.copy()
    if "totalShots" not in players:
        return players
    outfield = players.player_position.ne("G")
    no_shots = outfield & pd.to_numeric(players.totalShots, errors="coerce").eq(0)
    changed = False
    for key in ZERO_SHOT_TRAITS:
        raw = f"raw_{key}"
        if raw not in players:
            continue
        mask = no_shots & players[raw].isna()
        if mask.any():
            players.loc[mask, raw] = 0.0
            changed = True
    if changed:
        for key in ZERO_SHOT_TRAITS:
            if f"raw_{key}" in players:
                players[f"trait_level_{key}"] = pooled_level(players, key).where(outfield)
    return players


def pooled_level(players: pd.DataFrame, key: str, group_columns: tuple[str, ...] = ("player_position",)) -> pd.Series:
    """The profile pipeline's transform: shrink to the group median, robust scale (±3), 50 + 50·tanh."""
    trait = ALL_BY_KEY[key]
    raw = pd.to_numeric(players[f"raw_{key}"], errors="coerce")
    sample = pd.to_numeric(players.get(trait.sample_column, players["minutesPlayed"]), errors="coerce")
    adjusted = shrink_to_cohort(raw, sample, players, list(group_columns))
    scaled = adjusted.groupby([players[c] for c in group_columns], dropna=False).transform(robust_scale)
    return 50 + 50 * np.tanh(scaled)


def physical_unavailable_leagues(players: pd.DataFrame) -> set[str]:
    """Operation 4: leagues where under 50% of outfield players have physical tracking."""
    column = f"raw_{PHYSICAL_TRAITS[0]}"
    if column not in players:
        return set()
    outfield = players[players.player_position.ne("G")]
    coverage = outfield.groupby("competition")[column].apply(lambda s: s.notna().mean())
    return set(coverage[coverage < PHYSICAL_COVERAGE_THRESHOLD].index)


def add_extra_risk_columns(players: pd.DataFrame, prepared: pd.DataFrame | None) -> pd.DataFrame:
    """Per-90 counts for the extra risks, and the share of appearances started."""
    players = players.copy()
    if prepared is not None:
        counts = prepared[["player_id", *PREPARED_COUNTS]]
        players = players.drop(columns=[c for c in PREPARED_COUNTS if c in players]).merge(
            counts, on="player_id", how="left", validate="one_to_one")
    per90 = 90 / players["minutesPlayed"]
    if "errorLeadToGoal" in players:
        players["extra_errors_to_goal_per90"] = pd.to_numeric(players.errorLeadToGoal, errors="coerce") * per90
    if "redCards" in players:
        players["extra_red_cards_per90"] = pd.to_numeric(players.redCards, errors="coerce") * per90
    if "aerialLost" in players:
        aerial = pd.to_numeric(players.aerialLost, errors="coerce")
        players["extra_aerial_lost_per90"] = aerial * per90
        if "duelLost" in players:
            ground = (pd.to_numeric(players.duelLost, errors="coerce") - aerial).clip(lower=0)
            players["extra_ground_lost_per90"] = ground * per90
    if {"matchesStarted", "appearances"} <= set(players):
        appearances = pd.to_numeric(players.appearances, errors="coerce")
        players["extra_start_share"] = pd.to_numeric(players.matchesStarted, errors="coerce") / appearances.where(appearances > 0)
    return players


def team_style_table(teams: pd.DataFrame) -> pd.DataFrame:
    """The six team styles, each as a 0–100 percentile within the team's league."""
    rows = teams[teams.entity_type.eq("team")].copy()
    raw = {
        "possession": rows.passes_per_match,
        "direct": rows.long_balls_per_match / rows.passes_per_match,
        "pressing": rows.attacking_third_possession_wins_per_match,
        "attack": rows.shots_per_match,
        "goal_difference": rows.goals_per_match - rows.gk_goals_conceded_per_match,
        "shots_faced": rows.saves_per_match + rows.gk_goals_conceded_per_match,
    }
    table = rows[["competition"]].assign(_team=rows.entity_id.astype(str))
    for style in TEAM_STYLES:
        table[f"team_style_{style.key}"] = raw[style.key].groupby(rows.competition).rank(pct=True) * 100
    table["team_matches_played"] = pd.to_numeric(rows.get("matches_played"), errors="coerce")
    return table.drop_duplicates(["competition", "_team"])


def add_team_styles(players: pd.DataFrame, teams: pd.DataFrame | None) -> pd.DataFrame:
    """Join each player's team style profile and his share of the team's minutes."""
    players = players.drop(columns=[c for c in players if c.startswith("team_style_")], errors="ignore")
    if teams is None or teams.empty:
        return players
    merged = players.assign(_team=players.team_id.astype(str)).merge(
        team_style_table(teams), on=["competition", "_team"], how="left", validate="many_to_one").drop(columns="_team")
    merged["extra_team_minutes_share"] = merged.minutesPlayed / (merged.team_matches_played * 90)
    return merged


def style_links(players: pd.DataFrame) -> dict[str, dict[str, dict[str, float]]]:
    """Spearman rho per position between each searchable trait and each team style percentile."""
    styles = [f"team_style_{style.key}" for style in TEAM_STYLES if f"team_style_{style.key}" in players]
    links: dict[str, dict[str, dict[str, float]]] = {}
    if not styles:
        return links
    for position, group in players.groupby("player_position"):
        ranks = group[styles].rank()
        for trait in SEARCHABLE:
            column = f"raw_{trait.key}"
            if position not in trait.positions or column not in group:
                continue
            values = pd.to_numeric(group[column], errors="coerce")
            if values.notna().sum() < MIN_LINK_PAIRS or values.nunique() < 3:
                continue
            value_ranks = values.rank()
            rho = {style.removeprefix("team_style_"): float(value_ranks.corr(ranks[style])) for style in styles}
            links.setdefault(position, {})[trait.key] = {k: v for k, v in rho.items() if v == v}
    return links
