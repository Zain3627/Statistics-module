"""Refresh player data and build prepared CSVs without fetching heatmaps."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from statistics_module.data_preparation.aggregation import (
    add_player_metadata, aggregate_players_by_year, aggregate_weighted_seasons,
)
from statistics_module.data_preparation.csv_data import CsvScoutingDataLoader, save_csv
from statistics_module.data_preparation.output_paths import combined_directory, season_directory
from statistics_module.data_preparation.players_statistics import PlayersStatistics
from statistics_module.data_preparation.teams_players import TeamsPlayers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline", action="store_true",
        help="Rebuild from existing statistics and metadata CSVs without contacting SofaScore",
    )
    parser.add_argument(
        "--transport", choices=("curl-http3", "requests"), default="curl-http3",
        help="SofaScore transport (default: curl-http3)",
    )
    args = parser.parse_args()

    if not args.offline:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
        print("Refreshing player statistics from SofaScore...", flush=True)
        PlayersStatistics(transport=args.transport).get_players_statistics()
        # Metadata discovery reads the statistics CSVs, so it must run second.
        print("Refreshing player and team metadata from SofaScore...", flush=True)
        TeamsPlayers(transport=args.transport).get_teams_players()

    loader = CsvScoutingDataLoader()
    sources = loader.load()
    if not sources:
        raise FileNotFoundError("No configured competition-season player CSV files were found")
    yearly_statistics = aggregate_players_by_year(sources)
    metadata = loader.load_player_metadata()
    for year in loader.scouting_season_years:
        matching = [frame for frame in yearly_statistics if int(frame["season_year"].iloc[0]) == year]
        if not matching:
            print(f"No player statistics found for {year}; skipped {season_directory(year)}")
            continue
        players = add_player_metadata(matching[0], metadata)
        output = season_directory(year) / "player_prepared.csv"
        save_csv(players, output)
        print(f"Saved {len(players):,} players to {output}")

    statistics = aggregate_weighted_seasons(yearly_statistics, loader.season_weights)
    players = add_player_metadata(statistics, metadata)
    output = combined_directory(loader.scouting_season_years) / "player_prepared.csv"
    save_csv(players, output)
    print(f"Saved {len(players):,} players to {output} (statistics and metadata only)")


if __name__ == "__main__":
    try:
        main()
    except PermissionError as error:
        raise SystemExit(str(error)) from None
