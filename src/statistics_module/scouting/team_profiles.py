"""Team and league profiles (123 features per team/league × position) and team styles.

Ported from archive/src/statistics_module/team_embedding/pipeline.py (build_season)
and trait_search/data.py (team_style_table). The aggregation rules are unchanged:
- every domestic row of the league-season counts, each with the player's position;
  a player without a position counts as a goalkeeper only if he has goalkeeper events;
- a club's matches: the official schedule when given (finished seasons only),
  otherwise goalkeeper starts, otherwise roster starts / 11;
- a league profile sums its clubs' counts.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping

import pandas as pd

from statistics_module.scouting.team_features import COUNTS, FEATURES, GK_COUNTS, GK_EVIDENCE, features

POSITIONS = ("G", "D", "M", "F")
SCHEDULE_SOURCES = {"completed_schedule", "egyptian_group_schedule"}
# The provider leaves an expected-value total blank, rather than zero, when the
# player had no opportunity for it. Only that verified case becomes zero.
STRUCTURAL_ZERO = {"expectedGoals": "totalShots", "expectedAssists": "totalAttemptAssist"}
TEAM_STYLES = ("possession", "direct", "pressing", "attack", "goal_difference", "shots_faced")


def number(value) -> float | None:
    if value is None:
        return None
    if isinstance(value, str):
        if not value.strip():
            return None
        value = float(value)
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid numeric statistic: {value!r}") from error
    if math.isnan(result):
        return None
    if not 0 <= result < float("inf"):
        raise ValueError(f"Invalid count: {value!r}")
    return result


def goalkeeper(row: Mapping, position: str) -> bool:
    return position == "G" or (not position and any((number(row.get(field)) or 0) > 0 for field in GK_EVIDENCE))


def count_value(row: Mapping, field: str) -> float | None:
    value = number(row.get(field))
    if value is None and field in STRUCTURAL_ZERO and number(row.get(STRUCTURAL_ZERO[field])) == 0:
        return 0.0
    return value


def sum_counts(rows: list[dict]) -> dict[str, float | None]:
    """Null if a contributing player lacks a count (only structural zeros are filled)."""
    result = {}
    gk_rows = [row for row in rows if row["_position"] == "G"]
    for field in COUNTS:
        contributors = gk_rows if field in GK_COUNTS else rows
        values = [count_value(row, field) for row in contributors]
        result[field] = sum(values) if values and all(value is not None for value in values) else None
    return result


def combine_counts(groups: list[dict[str, float | None]]) -> dict[str, float | None]:
    return {field: sum(group[field] for group in groups)
            if groups and all(group[field] is not None for group in groups) else None for field in COUNTS}


def make_profile(*, season, competition, entity_type, entity_id, entity_name, position, matches,
                 team_count, expected, counts, missing, missing_minutes, complete,
                 excluded_team_ids="", match_count_verification="", match_count_warnings="") -> dict:
    return {
        "season_year": season, "competition": competition, "entity_type": entity_type,
        "entity_id": entity_id, "entity_name": entity_name, "position": position,
        "matches_played": matches, "contributing_team_count": team_count,
        "expected_team_count": expected, "excluded_team_ids": excluded_team_ids,
        "position_complete": missing == 0,
        "missing_position_players": missing, "missing_position_minutes": missing_minutes,
        "match_count_verification": match_count_verification,
        "match_count_warnings": match_count_warnings,
        "profile_complete": complete and match_count_verification in SCHEDULE_SOURCES,
        **features(counts, matches, position),
    }


def build_profiles(rows: pd.DataFrame, positions: Mapping[str, str], season: int,
                   league_names: Mapping[str, str],
                   excluded_names: Mapping[str, set[str]] | None = None,
                   scheduled_matches: Mapping[str, float] | None = None,
                   egyptian_groups: Mapping[str, float] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(whole profiles with position ALL, positional profiles G/D/M/F) for teams and leagues.

    rows: one row per player/team of the domestic leagues, with `competition`, string
    `player_id`/`team_id`, `team_name` and SofaScore camelCase statistics.
    positions: player_id -> G/D/M/F ("" or missing when unknown).
    scheduled_matches / egyptian_groups: only for finished seasons (official schedule).
    """
    excluded_names = excluded_names or {}
    scheduled_matches = scheduled_matches or {}
    whole: list[dict] = []
    positional: list[dict] = []
    for slug, frame in rows.groupby("competition", sort=True):
        clubs: dict[str, list[dict]] = defaultdict(list)
        for row in frame.to_dict("records"):
            position = positions.get(str(row["player_id"]), "") or ""
            row["_position"] = "G" if goalkeeper(row, position) else position
            clubs[str(row["team_id"])].append(row)
        exclusions = excluded_names.get(slug, set())
        accepted, excluded_team_ids = [], []
        for team_id, players in sorted(clubs.items()):
            names = {p["team_name"] for p in players}
            if len(names) != 1:
                raise ValueError(f"Conflicting names for {slug} team {team_id}: {names}")
            name = names.pop()
            if len({str(p["player_id"]) for p in players}) != len(players):
                raise ValueError(f"Duplicate player rows for {name} in {slug}")
            keepers = [p for p in players if p["_position"] == "G"]
            starts = [number(p.get("matchesStarted")) for p in keepers]
            gk_starts = sum(starts) if starts and all(v is not None and v.is_integer() for v in starts) else None
            unknown = [p for p in players if not p["_position"]]
            unknown_minutes = sum(number(p.get("minutesPlayed")) or 0 for p in unknown)
            all_starts = [number(p.get("matchesStarted")) for p in players]
            starter_total = sum(v for v in all_starts if v is not None)
            roster_matches = starter_total / 11
            warnings = []
            if name in exclusions:
                excluded_team_ids.append(team_id)
                continue
            cap = scheduled_matches.get(slug)
            if cap:
                matches, source = float(cap), "completed_schedule"
            elif egyptian_groups and slug == "egyptian_premier_league":
                matches = float(min((egyptian_groups["championship"], egyptian_groups["relegation"]),
                                    key=lambda total: abs(total - roster_matches)))
                source = "egyptian_group_schedule"
            elif gk_starts:
                matches, source = gk_starts, "goalkeeper_starts"
            else:
                matches, source = float(round(roster_matches)), "roster_starts"
            if matches <= 0:
                excluded_team_ids.append(team_id)
                continue
            if gk_starts != matches:
                warnings.append(f"gk_starts_{0 if gk_starts is None else int(gk_starts)}_vs_matches_{int(matches)}")
            accepted.append((team_id, name, players, matches, unknown, unknown_minutes, ";".join(warnings), source))
        expected = len(clubs) - sum(1 for players in clubs.values() if players[0]["team_name"] in exclusions)
        team_whole, team_positions = [], defaultdict(list)
        total_matches = total_missing = 0
        total_missing_minutes = 0.0
        for team_id, name, players, matches, unknown, unknown_minutes, warning_text, source in accepted:
            common = dict(season=season, competition=slug, entity_type="team", entity_id=team_id, entity_name=name,
                          matches=matches, team_count=1, expected=1, missing=len(unknown),
                          missing_minutes=unknown_minutes, complete=not unknown,
                          match_count_verification=source, match_count_warnings=warning_text)
            counts = sum_counts(players)
            team_whole.append(counts)
            total_matches += matches
            total_missing += len(unknown)
            total_missing_minutes += unknown_minutes
            whole.append(make_profile(**common, position="ALL", counts=counts))
            for position in POSITIONS:
                subset = [p for p in players if p["_position"] == position]
                if subset:
                    counts = sum_counts(subset)
                    team_positions[position].append(counts)
                    positional.append(make_profile(**common, position=position, counts=counts))
        if total_matches:
            sources = {item[7] for item in accepted}
            league = dict(season=season, competition=slug, entity_type="league", entity_id=slug,
                          entity_name=league_names.get(slug, slug), matches=total_matches,
                          team_count=len(accepted), expected=expected, missing=total_missing,
                          missing_minutes=total_missing_minutes, excluded_team_ids=";".join(excluded_team_ids),
                          match_count_verification=sources.pop() if len(sources) == 1 else "mixed",
                          complete=len(accepted) == expected and not total_missing)
            whole.append(make_profile(**league, position="ALL", counts=combine_counts(team_whole)))
            for position in POSITIONS:
                if team_positions[position]:
                    positional.append(make_profile(**league, position=position,
                                                   counts=combine_counts(team_positions[position])))
    return pd.DataFrame(whole), pd.DataFrame(positional)


def team_styles(whole: pd.DataFrame) -> pd.DataFrame:
    """The six team styles as 0-100 percentiles within the team's league, plus matches played."""
    rows = whole[whole.entity_type.eq("team")].copy()
    number_of = lambda column: pd.to_numeric(rows[column], errors="coerce")  # noqa: E731
    raw = {
        "possession": number_of("passes_per_match"),
        "direct": number_of("long_balls_per_match") / number_of("passes_per_match"),
        "pressing": number_of("attacking_third_possession_wins_per_match"),
        "attack": number_of("shots_per_match"),
        "goal_difference": number_of("goals_per_match") - number_of("gk_goals_conceded_per_match"),
        "shots_faced": number_of("saves_per_match") + number_of("gk_goals_conceded_per_match"),
    }
    table = rows[["competition", "entity_id"]].rename(columns={"entity_id": "team_id"}).copy()
    for style in TEAM_STYLES:
        table[f"team_style_{style}"] = raw[style].groupby(rows.competition).rank(pct=True) * 100
    table["team_matches_played"] = pd.to_numeric(rows["matches_played"], errors="coerce")
    return table.drop_duplicates(["competition", "team_id"]).reset_index(drop=True)


__all__ = ["FEATURES", "POSITIONS", "TEAM_STYLES", "build_profiles", "team_styles"]
