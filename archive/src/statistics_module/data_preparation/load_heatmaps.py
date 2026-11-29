"""Collect match heatmaps and merge player summaries into player_prepared.csv."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from statistics_module.data_preparation.csv_data import CsvScoutingDataLoader, save_csv
from statistics_module.data_preparation.heatmaps import HeatmapLoader
from statistics_module.data_preparation.match_heatmaps import (
    cached_partial_matches, collect, collection_season_year,
)
from statistics_module.data_preparation.output_paths import combined_directory, season_directory


def _merge_heatmaps(path: Path, event_ids: set[int], heatmaps: HeatmapLoader) -> int:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run load_player_data.py first.")
    players = pd.read_csv(path)
    summaries = heatmaps.summarize_players(players["player_id"], event_ids)
    players = players.drop(columns=[column for column in players if column.startswith("heatmap_")])
    players = players.merge(summaries, on="player_id", how="left", validate="one_to_one")
    save_csv(players, path)
    covered = int(players["heatmap_matches"].gt(0).sum())
    print(f"Saved {len(players):,} players to {path}; {covered:,} have heatmaps")
    return covered


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Merge previously collected heatmaps only")
    parser.add_argument(
        "--include-partial-cache", action="store_true",
        help="With --offline, also use cached heatmaps from incomplete matches",
    )
    parser.add_argument("--season-year", type=int, help="Season starting year, e.g. 2025")
    parser.add_argument("--competition", action="append", help="Competition slug; repeat for several")
    parser.add_argument("--max-matches", type=int, help="Stop after this many finished matches")
    parser.add_argument("--max-pages", type=int, default=100, help="Maximum fixture pages per competition")
    parser.add_argument("--request-delay", type=float, default=3.0, help="Minimum seconds between requests")
    parser.add_argument("--transport", choices=["curl-http3", "requests"], default="curl-http3")
    args = parser.parse_args()
    if args.max_matches is not None and args.max_matches < 1:
        parser.error("--max-matches must be positive")
    if args.max_pages < 1:
        parser.error("--max-pages must be positive")
    if args.request_delay < 0:
        parser.error("--request-delay cannot be negative")
    if args.include_partial_cache and not args.offline:
        parser.error("--include-partial-cache requires --offline")

    root = Path(__file__).resolve().parents[3]
    loader = CsvScoutingDataLoader()
    try:
        year = collection_season_year(loader, args.season_year)
    except ValueError as error:
        parser.error(str(error))
    year_output = season_directory(year) / "player_prepared.csv"
    combined_output = combined_directory(loader.scouting_season_years) / "player_prepared.csv"
    for output in (year_output, combined_output):
        if not output.is_file():
            parser.exit(1, f"Missing {output}. Run load_player_data.py first.\n")

    manifest_path = season_directory(year) / "last_season_heatmap_matches.csv"
    include_partial_cache = args.include_partial_cache
    if args.offline:
        if not manifest_path.is_file():
            parser.exit(1, f"Missing {manifest_path}. Collect heatmaps first.\n")
        manifest = pd.read_csv(manifest_path)
    else:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
        try:
            manifest = collect(
                season_year=year, competition_slugs=args.competition,
                max_matches=args.max_matches, max_pages=args.max_pages,
                request_delay=args.request_delay, transport=args.transport,
            )
        except PermissionError as error:
            if not manifest_path.is_file():
                parser.exit(1, f"Heatmap collection failed: {error}\n")
            print(f"Collection stopped: {error}", file=sys.stderr)
            print("Using saved complete and partial heatmaps from the local cache.", file=sys.stderr)
            manifest = pd.read_csv(manifest_path)
            include_partial_cache = True
        except (RuntimeError, ValueError) as error:
            parser.exit(1, f"Heatmap collection failed: {error}\n")

    if manifest.empty or "event_id" not in manifest or "players_with_heatmaps" not in manifest:
        parser.exit(1, "No collected match heatmaps. Player CSV was not updated.\n")
    event_ids = set(manifest["event_id"].dropna().astype(int))
    if not event_ids or not manifest["players_with_heatmaps"].gt(0).any():
        parser.exit(1, "No player heatmaps were returned. Player CSV was not updated.\n")
    heatmaps = HeatmapLoader(root / "data" / "heatmaps")
    if include_partial_cache:
        partial = cached_partial_matches(year, loader, heatmaps, event_ids)
        partial_output = season_directory(year) / "cached_partial_heatmap_matches.csv"
        save_csv(partial, partial_output)
        print(f"Found {len(partial)} incomplete matches with cached heatmaps; saved {partial_output}")
        event_ids.update(partial["event_id"].astype(int))
    _merge_heatmaps(year_output, event_ids, heatmaps)

    combined_event_ids = set(event_ids)
    for other_year in loader.scouting_season_years:
        if other_year == year:
            continue
        other_manifest = season_directory(other_year) / "last_season_heatmap_matches.csv"
        if other_manifest.is_file():
            combined_event_ids.update(pd.read_csv(other_manifest)["event_id"].dropna().astype(int))
    _merge_heatmaps(combined_output, combined_event_ids, heatmaps)


if __name__ == "__main__":
    main()
