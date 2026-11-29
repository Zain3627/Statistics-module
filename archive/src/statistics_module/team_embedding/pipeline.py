"""Build season-separated team and league profiles from domestic player exports.

Only the position is joined from current metadata. Clubs and counts always come
from the historical competition-season file. No live table or fixture count is
silently substituted for goalkeeper starts.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
import tomllib

from statistics_module.team_embedding.features import (
    COUNTS, FEATURES, GK_COUNTS, GK_EVIDENCE, features,
)

DOMESTIC = {
    "premier_league", "la_liga", "serie_a", "bundesliga", "ligue_1",
    "egyptian_premier_league", "saudi_pro_league", "turkish_super_lig",
}
POSITIONS = ("G", "D", "M", "F")
# Match denominators taken from the official schedule of a completed season.
SCHEDULE_SOURCES = {"completed_schedule", "egyptian_group_schedule"}
SUPPLEMENT_FIELDS = ("player_id", "player_name", "player_position", "source_url", "notes")
PROFILE_FIELDS = (
    "season_year", "competition", "entity_type", "entity_id", "entity_name",
    "position", "matches_played", "contributing_team_count", "expected_team_count",
    "excluded_team_ids", "position_complete", "missing_position_players", "missing_position_minutes",
    "match_count_verification", "match_count_warnings", "profile_complete", *FEATURES,
)
def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_rows(path: Path, rows: list[dict], fields: tuple[str, ...] | list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def number(value: str | None) -> float | None:
    if value is None or not value.strip():
        return None
    try:
        result = float(value)
    except ValueError as error:
        raise ValueError(f"Invalid numeric statistic: {value!r}") from error
    if not 0 <= result < float("inf"):
        raise ValueError(f"Invalid count: {value!r}")
    return result


def positions_by_id(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for row in read_rows(path):
        player_id = row["player_id"].strip()
        position = row["player_position"].strip().upper()
        if position and position not in POSITIONS:
            raise ValueError(f"Unknown position for {player_id}: {position}")
        if player_id in values and values[player_id] and position and values[player_id] != position:
            raise ValueError(f"Conflicting positions for player {player_id} in {path}")
        values[player_id] = position or values.get(player_id, "")
    return values


def supplement_positions(path: Path, source_rows: list[dict], baseline: dict[str, str]) -> dict[str, str]:
    """Preserve researched entries; create/update a review CSV for new missing IDs."""
    existing = read_rows(path) if path.is_file() else []
    by_id: dict[str, dict] = {}
    for row in existing:
        pid = row["player_id"].strip()
        if pid in by_id:
            raise ValueError(f"Duplicate supplemental player ID: {pid}")
        by_id[pid] = row
    missing = {row["player_id"]: row["player_name"] for row in source_rows
               if not baseline.get(row["player_id"])}
    for pid, name in sorted(missing.items()):
        if pid not in by_id:
            by_id[pid] = dict(player_id=pid, player_name=name, player_position="", source_url="", notes="needs research")
    if not path.is_file() or len(by_id) != len(existing):
        write_rows(path, [by_id[key] for key in sorted(by_id, key=lambda x: (0, int(x)) if x.isdigit() else (1, x))], SUPPLEMENT_FIELDS)
    positions = {}
    for pid, row in by_id.items():
        pos = row.get("player_position", "").strip().upper()
        if pos and pos not in POSITIONS:
            raise ValueError(f"Invalid supplemental position for {pid}: {pos}")
        if pos and baseline.get(pid) and baseline[pid] != pos:
            raise ValueError(f"Conflicting baseline/supplement positions for player {pid}")
        positions[pid] = pos
    return positions


def goalkeeper(row: dict, position: str) -> bool:
    # A known outfield position wins over isolated goalkeeper-like events;
    # such conflicting events mark the profile incomplete, not GK starts.
    return position == "G" or (not position and any((number(row.get(field)) or 0) > 0 for field in GK_EVIDENCE))


# The provider leaves an expected-value total blank, rather than zero, when the
# player had no opportunity for it. Only that verified case becomes zero.
STRUCTURAL_ZERO = {"expectedGoals": "totalShots", "expectedAssists": "totalAttemptAssist"}


def count_value(row: dict, field: str) -> float | None:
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
    return {field: sum(group[field] for group in groups) if groups and all(group[field] is not None for group in groups) else None for field in COUNTS}


def make_profile(*, season: int, competition: str, entity_type: str,
                 entity_id: str, entity_name: str, position: str,
                 matches: float, team_count: int, expected: int,
                 counts: dict, missing: int, missing_minutes: float,
                 complete: bool, excluded_team_ids: str = "",
                 match_count_verification: str = "pending_aligned_table",
                 match_count_warnings: str = "") -> dict:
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


def build_season(year: int, module_root: Path, web_metadata: Path) -> tuple[list[dict], list[dict]]:
    """Create both seasonal profile types without writing them."""
    with (module_root / "config/competitions.toml").open("rb") as stream:
        config = tomllib.load(stream)
    settings = config["settings"]
    metadata = positions_by_id(web_metadata)
    season = f"{year % 100:02d}_{(year + 1) % 100:02d}"
    sources: list[tuple[dict, Path, list[dict]]] = []
    for competition in config["competitions"]:
        if competition["slug"] not in DOMESTIC:
            continue
        path = module_root / settings["data_dir"] / competition["slug"] / settings["player_statistics_filename"].format(
            file_prefix=competition["file_prefix"], season=season,
        )
        if not path.is_file():
            raise FileNotFoundError(f"Missing domestic season export: {path}")
        sources.append((competition, path, read_rows(path)))
    all_rows = [row for _, _, rows in sources for row in rows]
    supplement = supplement_positions(module_root / "data/processed" / str(year) / "players_position.csv", all_rows, metadata)
    whole: list[dict] = []
    positional: list[dict] = []
    for competition, path, rows in sources:
        slug = competition["slug"]
        clubs: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            if not row["player_id"] or not row["team_id"]:
                raise ValueError(f"Missing player/team identity in {path}")
            position = metadata.get(row["player_id"]) or supplement.get(row["player_id"], "")
            row["_position"] = "G" if goalkeeper(row, position) else position
            clubs[row["team_id"]].append(row)
        accepted = []
        excluded_team_ids = []
        exclusions = settings.get("team_embedding_excluded_clubs", {}).get(str(year), {}).get(slug, {}).get("names", [])
        for team_id, players in sorted(clubs.items(), key=lambda pair: pair[0]):
            names = {p["team_name"] for p in players}
            if len(names) != 1:
                raise ValueError(f"Conflicting names for {slug} team {team_id}: {names}")
            name = names.pop()
            if len({p["player_id"] for p in players}) != len(players):
                raise ValueError(f"Duplicate player/team/season rows for {name} in {path}")
            keepers = [p for p in players if p["_position"] == "G"]
            starts = [number(p.get("matchesStarted")) for p in keepers]
            gk_starts = sum(starts) if starts and all(v is not None and v.is_integer() for v in starts) else None
            appearances = [number(p.get("appearances")) for p in players]
            maximum = max((v for v in appearances if v is not None), default=0)
            unknown = [p for p in players if not p["_position"]]
            unknown_minutes = sum(number(p.get("minutesPlayed")) or 0 for p in unknown)
            all_starts = [number(p.get("matchesStarted")) for p in players]
            all_minutes = [number(p.get("minutesPlayed")) for p in players]
            starter_total = sum(v for v in all_starts if v is not None)
            minute_total = sum(v for v in all_minutes if v is not None)
            reason = []
            warnings = []
            if name in exclusions:
                reason.append("excluded_nonmember")
            # Season exports hold one row per player, filed under one club, so a
            # within-league transfer moves all of a keeper's starts to one club.
            # Goalkeeper starts therefore never exclude a club: a completed season
            # uses the official schedule (Egypt: the club's group, read from its
            # roster starts / 11); otherwise keeper starts, else roster starts / 11.
            cap = settings.get("team_embedding_matches", {}).get(slug)
            completed = year in settings.get("team_embedding_completed_seasons", [])
            roster_matches = starter_total / 11
            if completed and cap:
                matches, source = float(cap), "completed_schedule"
            elif completed and slug == "egyptian_premier_league":
                groups = settings["egyptian_match_groups"][str(year)]
                matches = float(min((groups["championship"], groups["relegation"]),
                                    key=lambda total: abs(total - roster_matches)))
                source = "egyptian_group_schedule"
            elif gk_starts:
                matches, source = gk_starts, "goalkeeper_starts"
            else:
                matches, source = float(round(roster_matches)), "roster_starts"
            if matches <= 0 and not reason:
                reason.append("no_matches")
            if gk_starts != matches:
                warnings.append(f"gk_starts_{0 if gk_starts is None else int(gk_starts)}_vs_matches_{int(matches)}")
            if gk_starts is not None and gk_starts < maximum:
                warnings.append("gk_starts_below_max_appearances")
            conflicts = sum(bool(metadata.get(p["player_id"]) not in ("", "G", None)
                                 and any((number(p.get(field)) or 0) > 0 for field in GK_EVIDENCE))
                            for p in players)
            if conflicts:
                warnings.append(f"outfielder_has_gk_event:{conflicts}")
            if matches > 0 and (any(v is None for v in all_starts) or abs(starter_total - 11 * matches) > .1 * 11 * matches):
                warnings.append("roster_starts_do_not_reconcile")
            if matches > 0 and (any(v is None for v in all_minutes) or not 750 * matches <= minute_total <= 1250 * matches):
                warnings.append("roster_minutes_outside_expected_range")
            if reason:
                excluded_team_ids.append(team_id)
                continue
            accepted.append((team_id, name, players, matches, unknown, unknown_minutes, ";".join(warnings), source))
        expected = len(clubs) - sum(name in exclusions for group in clubs.values() for name in {group[0]["team_name"]})
        team_whole_counts = []
        team_position_counts: dict[str, list[dict]] = defaultdict(list)
        total_matches = 0
        total_missing = 0
        total_missing_minutes = 0.0
        for team_id, name, players, matches, unknown, unknown_minutes, warning_text, verification in accepted:
            counts = sum_counts(players)
            team_whole_counts.append(counts)
            total_matches += matches
            total_missing += len(unknown)
            total_missing_minutes += unknown_minutes
            whole.append(make_profile(season=year, competition=slug, entity_type="team", entity_id=team_id,
                                      entity_name=name, position="ALL", matches=matches, team_count=1, expected=1,
                                      counts=counts, missing=len(unknown), missing_minutes=unknown_minutes,
                                      complete=not unknown, match_count_verification=verification,
                                      match_count_warnings=warning_text))
            for position in POSITIONS:
                subset = [p for p in players if p["_position"] == position]
                if not subset:
                    continue
                counts = sum_counts(subset)
                team_position_counts[position].append(counts)
                positional.append(make_profile(season=year, competition=slug, entity_type="team", entity_id=team_id,
                                               entity_name=name, position=position, matches=matches, team_count=1,
                                               expected=1, counts=counts, missing=len(unknown),
                                               missing_minutes=unknown_minutes, complete=not unknown,
                                               match_count_verification=verification,
                                               match_count_warnings=warning_text))
        if total_matches:
            league_kwargs = dict(season=year, competition=slug, entity_type="league", entity_id=slug,
                                 entity_name=competition["name"], matches=total_matches,
                                 team_count=len(accepted), expected=expected, missing=total_missing,
                                 missing_minutes=total_missing_minutes,
                                 excluded_team_ids=";".join(excluded_team_ids),
                                 match_count_verification=(
                                     accepted[0][7] if len({item[7] for item in accepted}) == 1 else "mixed"
                                 ) if accepted else "none",
                                 complete=len(accepted) == expected and not total_missing)
            whole.append(make_profile(**league_kwargs, position="ALL", counts=combine_counts(team_whole_counts)))
            for position in POSITIONS:
                if team_position_counts[position]:
                    positional.append(make_profile(**league_kwargs, position=position,
                                                   counts=combine_counts(team_position_counts[position])))
    return whole, positional


def run(module_root: Path | None = None, web_metadata: Path | None = None) -> None:
    module_root = module_root or Path(__file__).resolve().parents[3]
    web_metadata = web_metadata or module_root.parent / "web-app/data/teams_players.csv"
    with (module_root / "config/competitions.toml").open("rb") as stream:
        years = tomllib.load(stream)["settings"]["scouting_season_years"]
    for year in years:
        whole, positional = build_season(year, module_root, web_metadata)
        destination = module_root / "data/processed" / str(year)
        write_rows(destination / "team_league_embedding_data.csv", whole, PROFILE_FIELDS)
        write_rows(destination / "team_league_position_embedding_data.csv", positional, PROFILE_FIELDS)
        print(f"{year}: {len(whole)} whole, {len(positional)} position profiles")
