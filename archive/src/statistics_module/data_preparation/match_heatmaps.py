"""Match discovery and heatmap collection used by load_heatmaps.py."""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from datetime import date
from pathlib import Path

import pandas as pd

from statistics_module.data_preparation.csv_data import CsvScoutingDataLoader, save_csv
from statistics_module.data_preparation.heatmaps import HeatmapLoader
from statistics_module.data_preparation.output_paths import season_directory

LOGGER = logging.getLogger(__name__)


def last_completed_season_year(today: date) -> int:
    """Use July as the boundary between European football seasons."""
    return today.year - (1 if today.month >= 7 else 2)


def collection_season_year(loader: CsvScoutingDataLoader, season_year: int | None) -> int:
    """Choose the latest completed configured season unless one is specified."""
    completed = last_completed_season_year(date.today())
    year = season_year if season_year is not None else max(
        (candidate for candidate in loader.scouting_season_years if candidate <= completed),
        default=completed,
    )
    if year not in loader.scouting_season_years:
        raise ValueError(f"Season {year} is not in scouting_season_years: {loader.scouting_season_years}")
    return year


def season_start_year(label: object) -> int | None:
    """Accept SofaScore labels such as 25/26 and 2025/2026."""
    match = re.match(r"^(\d{2}|\d{4})(?:/|-)", str(label))
    if match is None:
        return None
    start = int(match.group(1))
    return 2000 + start if start < 100 else start


def lineup_player_ids(payload: dict) -> set[int]:
    """Extract player IDs from both home and away lineup entries."""
    ids: set[int] = set()
    for side in ("home", "away"):
        side_data = payload.get(side) or {}
        entries = side_data.get("players", []) if isinstance(side_data, dict) else []
        if not isinstance(entries, list):
            continue
        for entry in entries:
            player = entry.get("player", {}) if isinstance(entry, dict) else {}
            if isinstance(player, dict) and player.get("id") is not None:
                ids.add(int(player["id"]))
    return ids


def finished_events(payload: dict) -> list[dict]:
    events = payload.get("events", [])
    if not isinstance(events, list):
        return []
    return [
        event for event in events
        if isinstance(event, dict) and event.get("id") is not None
        and isinstance(event.get("status"), dict)
        and (event["status"].get("type") == "finished"
             or event["status"].get("code") == 100)
    ]


def cached_partial_matches(
    year: int, loader: CsvScoutingDataLoader, heatmaps: HeatmapLoader,
    completed_event_ids: set[int],
) -> pd.DataFrame:
    """Audit locally cached heatmaps from unfinished match collection."""
    files_by_event: dict[int, list[Path]] = defaultdict(list)
    for path in heatmaps.cache_dir.glob("*/event_*.json"):
        try:
            event_id = int(path.stem.removeprefix("event_"))
        except ValueError:
            continue
        if event_id not in completed_event_ids:
            files_by_event[event_id].append(path)

    rows: list[dict] = []
    seen: set[int] = set()
    for competition in loader.competitions:
        tournament_id = int(competition["tournament_id"])
        matches_dir = heatmaps.cache_dir / "matches" / str(tournament_id)
        seasons = heatmaps._json(matches_dir / "seasons.json", "")
        if not seasons:
            continue
        matching = [season for season in seasons.get("seasons", [])
                    if season_start_year(season.get("year")) == year]
        if not matching:
            continue
        season_id = int(matching[0]["id"])
        for page in (matches_dir / str(season_id)).glob("events_last_*.json"):
            payload = heatmaps._json(page, "")
            if not payload:
                continue
            for event in finished_events(payload):
                event_id = int(event["id"])
                if event_id in seen or event_id not in files_by_event:
                    continue
                seen.add(event_id)
                covered = sum(
                    bool((heatmaps._json(path, "") or {}).get("heatmap"))
                    for path in files_by_event[event_id]
                )
                if covered:
                    rows.append({
                        "season_year": year,
                        "competition": competition["slug"],
                        "event_id": event_id,
                        "cached_player_responses": len(files_by_event[event_id]),
                        "players_with_heatmaps": covered,
                    })
    return pd.DataFrame(rows, columns=[
        "season_year", "competition", "event_id",
        "cached_player_responses", "players_with_heatmaps",
    ])


def collect(
    *, season_year: int | None = None, competition_slugs: list[str] | None = None,
    max_matches: int | None = None, max_pages: int = 100, request_delay: float = 3.0,
    transport: str = "curl-http3",
    heatmap_loader: HeatmapLoader | None = None,
) -> pd.DataFrame:
    """Fetch match lists, lineups, and heatmaps for players in source CSVs."""
    loader = CsvScoutingDataLoader()
    year = collection_season_year(loader, season_year)
    unknown = set(competition_slugs or []) - {item["slug"] for item in loader.competitions}
    if unknown:
        raise ValueError(f"Unknown competition slug(s): {sorted(unknown)}")
    root = Path(__file__).resolve().parents[3]
    heatmaps = heatmap_loader or HeatmapLoader(
        root / "data" / "heatmaps", fetch=True, delay=request_delay,
        transport=transport,
    )
    output = season_directory(year) / "last_season_heatmap_matches.csv"
    columns = [
        "season_year", "competition", "event_id",
        "lineup_players_in_statistics", "players_with_heatmaps",
    ]
    if output.is_file():
        previous = pd.read_csv(output)
        if not set(columns).issubset(previous.columns):
            raise ValueError(f"Invalid match manifest: {output}")
        previous = previous.loc[previous["season_year"].eq(year), columns]
        rows = previous.drop_duplicates(subset="event_id", keep="last").to_dict("records")
    else:
        rows = []
    seen_events = {int(row["event_id"]) for row in rows}

    def checkpoint() -> pd.DataFrame:
        manifest = pd.DataFrame(rows, columns=columns)
        save_csv(manifest, output)
        return manifest

    if max_matches is not None and len(rows) >= max_matches:
        return checkpoint()
    stop = False
    season_code = f"{year % 100:02d}_{(year + 1) % 100:02d}"

    for competition in loader.competitions:
        if competition_slugs and competition["slug"] not in competition_slugs:
            continue
        source_path = loader.data_dir / competition["slug"] / loader.filename_template.format(
            file_prefix=competition["file_prefix"], season=season_code,
            slug=competition["slug"],
        )
        if not source_path.is_file():
            LOGGER.info("No source player CSV for %s in %s", competition["slug"], year)
            continue
        player_ids = set(pd.read_csv(source_path, usecols=["player_id"])["player_id"].dropna().astype(int))
        tournament_id = int(competition["tournament_id"])
        seasons = heatmaps._json(
            heatmaps.cache_dir / "matches" / str(tournament_id) / "seasons.json",
            f"/unique-tournament/{tournament_id}/seasons",
        )
        if seasons is None:
            raise RuntimeError(f"Could not load seasons for {competition['slug']}; see request warning above")
        matching = [item for item in seasons.get("seasons", [])
                    if season_start_year(item.get("year")) == year]
        if not matching:
            LOGGER.warning("No SofaScore season ID for %s %s", competition["slug"], year)
            continue
        season_id = int(matching[0]["id"])

        for page in range(max_pages):
            events = heatmaps._json(
                heatmaps.cache_dir / "matches" / str(tournament_id)
                / str(season_id) / f"events_last_{page}.json",
                f"/unique-tournament/{tournament_id}/season/{season_id}/events/last/{page}",
            )
            if events is None:
                raise RuntimeError(f"Could not load match page {page} for {competition['slug']}")
            page_events = events.get("events", [])
            if not page_events:
                break
            for event in finished_events(events):
                event_id = int(event["id"])
                if event_id in seen_events:
                    continue
                seen_events.add(event_id)
                lineup = heatmaps._json(
                    heatmaps.cache_dir / "matches" / "lineups" / f"{event_id}.json",
                    f"/event/{event_id}/lineups",
                )
                if lineup is None:
                    raise RuntimeError(f"Could not load lineup for event {event_id}")
                eligible = lineup_player_ids(lineup) & player_ids
                covered = 0
                for player_id in sorted(eligible):
                    response = heatmaps._json(
                        heatmaps.cache_dir / str(player_id) / f"event_{event_id}.json",
                        f"/event/{event_id}/player/{player_id}/heatmap",
                    )
                    if response is None:
                        raise RuntimeError(f"Could not load heatmap for event {event_id}, player {player_id}")
                    covered += bool(response.get("heatmap"))
                rows.append({
                    "season_year": year, "competition": competition["slug"],
                    "event_id": event_id, "lineup_players_in_statistics": len(eligible),
                    "players_with_heatmaps": covered,
                })
                checkpoint()
                print(f"{competition['slug']} event {event_id}: {covered}/{len(eligible)} heatmaps", flush=True)
                if max_matches is not None and len(rows) >= max_matches:
                    stop = True
                    break
            if stop or events.get("hasNextPage") is False:
                break
        if stop:
            break

    manifest = checkpoint()
    print(f"Saved {len(manifest)} match records to {output}; "
          f"{int(manifest['players_with_heatmaps'].sum())} player-match heatmaps")
    return manifest
