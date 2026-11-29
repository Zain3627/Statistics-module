"""Current squads of one domestic league: player details, club metadata, memberships.

    .venv/bin/python -m statistics_module.pipelines.squads        # shows the leagues and asks for an index
    .venv/bin/python -m statistics_module.pipelines.squads 3      # Serie A (order of [squads].leagues)
    .venv/bin/python -m statistics_module.pipelines.squads 3 --refresh   # ignore cached squads

Steps for the chosen league:
1. Clubs: the clubs with statistics in Supabase for the league's [squads].season
   (config/competitions.toml; 2026 = 2026/27). Load that season first with
   current_stats (season being played) or historical_stats (finished season).
2. Squads: one SofaScore request per club (/team/{id}/players), each saved in
   data/cache/squads/<league>/team_<id>.json. Cached squads younger than
   [squads].cache_max_age_days are reused, so an interrupted run continues with the
   clubs still missing.
3. Save data/squads/<season>/<league>.csv (one row per squad player: club,
   player details, jersey, market value, contract).
4. Upload, in one transaction: club metadata (teams), player details (players:
   new players inserted, details filled), current squads (player_team_memberships:
   this league's clubs' rows replaced).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from statistics_module.config import Config, load_config
from statistics_module.db import squads as squads_db
from statistics_module.sofascore import SofaScoreClient

from statistics_module.pipelines.stats_common import write_atomic

logger = logging.getLogger(__name__)
FEET = {"Left", "Right", "Both"}
POSITIONS = {"G", "D", "M", "F"}


# -- cache -----------------------------------------------------------------------

def league_cache_dir(data_dir: Path, league: str) -> Path:
    return data_dir / "cache" / "squads" / league


def squads_file_path(data_dir: Path, season: int, league: str) -> Path:
    return data_dir / "squads" / str(season) / f"{league}.csv"


def save_squads_file(path: Path, teams: pd.DataFrame, players: pd.DataFrame, memberships: pd.DataFrame) -> pd.DataFrame:
    """One row per squad player: club, player details, membership (written atomically)."""
    club_columns = teams.rename(columns={"source_id": "team_source_id", "name": "team_name", "slug": "team_slug",
                                         "short_name": "team_short_name", "name_code": "team_name_code",
                                         "country": "team_country"})
    player_columns = players.rename(columns={column: f"player_{column}" for column in players.columns})
    frame = (memberships.merge(club_columns, on="team_source_id", how="left")
             .merge(player_columns, on="player_source_id", how="left"))
    first = ["team_source_id", "team_name", "player_source_id", "player_name", "player_position"]
    frame = frame[first + [column for column in frame.columns if column not in first]]
    frame = frame.sort_values(["team_name", "player_position", "player_name"], na_position="last")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)
    return frame


class SquadCache:
    """One JSON file per club: {"team_id", "fetched_at", "players": [...]}."""

    def __init__(self, directory: Path, max_age_seconds: float) -> None:
        self.directory = directory
        self.max_age_seconds = max_age_seconds

    def path(self, team_id: int) -> Path:
        return self.directory / f"team_{team_id}.json"

    def get(self, team_id: int) -> dict | None:
        path = self.path(team_id)
        if not path.is_file() or time.time() - path.stat().st_mtime > self.max_age_seconds:
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None

    def put(self, team_id: int, players: list[dict]) -> dict:
        entry = {"team_id": team_id, "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "players": players}
        write_atomic(self.path(team_id), json.dumps(entry, ensure_ascii=False))
        return entry

    def fresh_count(self, team_ids) -> int:
        return sum(1 for team_id in team_ids if self.get(team_id) is not None)

    def uploaded(self) -> dict | None:
        path = self.directory / "uploaded.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def mark_uploaded(self, info: dict) -> None:
        write_atomic(self.directory / "uploaded.json", json.dumps(info, indent=1))


def fetch_squads(client_factory, clubs: list[tuple[int, str]], cache: SquadCache,
                 refresh: bool = False) -> list[dict]:
    """Every club's cached entry, requesting only clubs without a fresh cache file."""
    entries, client, fetched = [], None, 0
    for position, (team_id, name) in enumerate(clubs, start=1):
        entry = None if refresh else cache.get(team_id)
        if entry is None:
            client = client or client_factory()
            logger.info("[%s/%s] %s", position, len(clubs), name)
            entry = cache.put(team_id, client.team_players(team_id))
            fetched += 1
        entries.append(entry)
    logger.info("%s squads downloaded, %s from cache", fetched, len(clubs) - fetched)
    return entries


# -- parsing ---------------------------------------------------------------------

def _date_from_iso(value) -> str | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value)).date().isoformat()
    except ValueError:
        return None


def _date_from_timestamp(value) -> str | None:
    if value in (None, ""):
        return None
    try:
        return datetime.fromtimestamp(int(value), tz=timezone.utc).date().isoformat()
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def _small_int(value) -> int | None:
    try:
        number = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return number if 0 < number < 32767 else None


def _market_value(player: dict):
    raw = player.get("proposedMarketValueRaw") or {}
    value = raw.get("value") if raw.get("currency", "EUR") == "EUR" else None
    return value if value is not None else player.get("proposedMarketValue")


def squad_frames(entries: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    """Cached squad entries -> (teams, players, memberships, duplicate players dropped)."""
    teams, players, memberships, seen = {}, {}, [], set()
    duplicates = 0
    for entry in entries:
        team_id = int(entry["team_id"])
        captured_at = entry["fetched_at"]
        for player in entry["players"]:
            club = player.get("team") or {}
            if club.get("id") == team_id and team_id not in teams:
                teams[team_id] = {"source_id": team_id, "name": club.get("name"), "slug": club.get("slug"),
                                  "short_name": club.get("shortName"), "name_code": club.get("nameCode"),
                                  "country": (club.get("country") or {}).get("name")}
            player_id = player.get("id")
            if player_id is None or not player.get("name"):
                continue
            player_id = int(player_id)
            if player_id in seen:
                duplicates += 1
                logger.info("Player %s (%s) is listed by two clubs; keeping the first", player.get("name"), player_id)
                continue
            seen.add(player_id)
            foot, position = player.get("preferredFoot"), player.get("position")
            players[player_id] = {
                "source_id": player_id, "name": player["name"], "slug": player.get("slug"),
                "short_name": player.get("shortName"), "first_name": player.get("firstName") or None,
                "last_name": player.get("lastName") or None,
                "date_of_birth": _date_from_iso(player.get("dateOfBirth"))
                or _date_from_timestamp(player.get("dateOfBirthTimestamp")),
                "height_cm": _small_int(player.get("height")),
                "preferred_foot": foot if foot in FEET else None,
                "country": (player.get("country") or {}).get("name"),
                "position": position if position in POSITIONS else None,
            }
            memberships.append({
                "player_source_id": player_id, "team_source_id": team_id,
                "jersey_number": _small_int(player.get("jerseyNumber") or player.get("shirtNumber")),
                "market_value": _market_value(player),
                "contract_until": _date_from_timestamp(player.get("contractUntilTimestamp")),
                "captured_at": captured_at,
            })
        if team_id not in teams:  # squad empty or players filed under another club object
            teams[team_id] = {"source_id": team_id, "name": None, "slug": None, "short_name": None,
                              "name_code": None, "country": None}
    team_frame = pd.DataFrame(list(teams.values()), columns=squads_db.TEAM_COLUMNS)
    player_frame = pd.DataFrame(list(players.values()), columns=squads_db.PLAYER_COLUMNS)
    membership_frame = pd.DataFrame(memberships, columns=squads_db.MEMBERSHIP_COLUMNS)
    # Integer columns with gaps would otherwise become floats (8.0), which smallint rejects.
    for frame, columns in ((team_frame, ["source_id"]), (player_frame, ["source_id", "height_cm"]),
                           (membership_frame, ["player_source_id", "team_source_id", "jersey_number"])):
        for column in columns:
            frame[column] = frame[column].astype("Int64")
    return team_frame, player_frame, membership_frame, duplicates


# -- choosing a league -------------------------------------------------------------

@dataclass
class LeagueStatus:
    index: int
    slug: str
    name: str
    clubs: int
    cached: int
    uploaded_at: str | None


def league_statuses(connection, config: Config) -> list[LeagueStatus]:
    max_age = config.squads.cache_max_age_days * 86400
    statuses = []
    for index, slug in enumerate(config.squads.leagues, start=1):
        _, clubs = squads_db.league_clubs(connection, slug, config.squads.season)
        cache = SquadCache(league_cache_dir(config.settings.data_dir, slug), max_age)
        uploaded = cache.uploaded()
        statuses.append(LeagueStatus(index, slug, config.competition(slug).name, len(clubs),
                                     cache.fresh_count(team_id for team_id, _ in clubs),
                                     uploaded["uploaded_at"] if uploaded else None))
    return statuses


def print_menu(statuses: list[LeagueStatus], season: int | None = None) -> None:
    if season is not None:
        print(f"\nClubs of the {season}/{str(season + 1)[-2:]} season ([squads].season); 0 clubs = season not loaded yet.")
    print(f"\n{'#':>2}  {'league':<26} {'clubs':>5} {'cached':>7}  last upload")
    for s in statuses:
        print(f"{s.index:>2}  {s.name:<26} {s.clubs:>5} {s.cached:>7}  {s.uploaded_at or '-'}")


def ask_index(statuses: list[LeagueStatus], read=input, season: int | None = None) -> int:
    print_menu(statuses, season)
    valid = {s.index for s in statuses}
    while True:
        answer = read(f"\nWhich league? [1-{len(statuses)}]: ").strip()
        if answer.isdigit() and int(answer) in valid:
            return int(answer)
        print(f"Please enter a number between 1 and {len(statuses)}.")


# -- pipeline ----------------------------------------------------------------------

def run(connection, config: Config, index: int, refresh: bool = False, client_factory=None) -> dict:
    leagues = config.squads.leagues
    if not 1 <= index <= len(leagues):
        raise SystemExit(f"Index must be between 1 and {len(leagues)}: "
                         + ", ".join(f"{i}={slug}" for i, slug in enumerate(leagues, start=1)))
    slug = leagues[index - 1]
    season = config.squads.season
    year, clubs = squads_db.league_clubs(connection, slug, season)
    if not clubs:
        if season is None:
            raise SystemExit(f"{slug} has no statistics in Supabase yet; run historical_stats or current_stats first.")
        raise SystemExit(
            f"{slug} has no {season}/{str(season + 1)[-2:]} statistics in Supabase, so its clubs are unknown. "
            f"Load that season first, e.g. `python -m statistics_module.pipelines.current_stats "
            f"--competitions {slug}`, or change [squads].season in config/competitions.toml.")
    logger.info("%s: %s clubs (season %s/%s)", slug, len(clubs), year, str(year + 1)[-2:])
    settings = config.settings
    client_factory = client_factory or (lambda: SofaScoreClient(settings.request_delay_seconds))
    cache = SquadCache(league_cache_dir(settings.data_dir, slug), config.squads.cache_max_age_days * 86400)
    entries = fetch_squads(client_factory, clubs, cache, refresh)

    teams, players, memberships, duplicates = squad_frames(entries)
    names = dict(clubs)
    teams["name"] = teams["name"].fillna(teams["source_id"].map(names))
    squads_file = squads_file_path(settings.data_dir, year, slug)
    save_squads_file(squads_file, teams, players, memberships)
    logger.info("Saved %s", squads_file)
    with connection.transaction():
        counts = squads_db.upload_squads(connection, teams, players, memberships)
    summary = {
        "league": slug, "season": year, "uploaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "clubs": len(clubs), "players_inserted": counts.players_inserted,
        "players_updated": counts.players_updated, "memberships_removed": counts.memberships_removed,
        "memberships_written": counts.memberships_written, "duplicate_players": duplicates,
        "missing_position": int(players["position"].isna().sum()),
        "missing_date_of_birth": int(players["date_of_birth"].isna().sum()),
        "file": str(squads_file),
    }
    cache.mark_uploaded(summary)
    return summary


def print_summary(summary: dict) -> None:
    print(f"\n{summary['league']} ({summary['season']}/{str(summary['season'] + 1)[-2:]}): {summary['clubs']} clubs")
    print(f"  players: {summary['players_inserted']} inserted, {summary['players_updated']} updated")
    print(f"  memberships: {summary['memberships_written']} written ({summary['memberships_removed']} old rows removed)")
    print(f"  without position: {summary['missing_position']}, without date of birth: "
          f"{summary['missing_date_of_birth']}, listed by two clubs: {summary['duplicate_players']}")
    print(f"  saved: {summary['file']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m statistics_module.pipelines.squads", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("index", type=int, nargs="?", help="league index from [squads].leagues (1 = first)")
    parser.add_argument("--refresh", action="store_true", help="download every squad again, ignoring the cache")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    config = load_config()
    if not config.squads.leagues:
        raise SystemExit("No leagues in [squads] of config/competitions.toml.")

    from statistics_module.db import connect

    with connect(autocommit=True) as connection:
        index = args.index if args.index is not None else ask_index(league_statuses(connection, config), season=config.squads.season)
        summary = run(connection, config, index, args.refresh)
    print_summary(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
