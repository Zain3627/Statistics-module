"""Build traits, normalized levels, and embeddings from player_prepared.csv."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from statistics_module.data_preparation.csv_data import CsvScoutingDataLoader, save_csv
from statistics_module.data_preparation.output_paths import combined_directory, season_directory
from statistics_module.feature_pipeline.player_traits import prepare_player_trait_profiles


def main() -> None:
    years = CsvScoutingDataLoader().scouting_season_years
    directories = [season_directory(year) for year in years] + [combined_directory(years)]
    for directory in directories:
        source = directory / "player_prepared.csv"
        if not source.is_file():
            if directory == combined_directory(years):
                raise FileNotFoundError(f"Run load_player_data.py first: {source}")
            continue
        players = pd.read_csv(source)
        profiles = prepare_player_trait_profiles(
            players, cohort_columns=["player_position"], minimum_minutes=450,
        )
        output = directory / "player_trait_profiles.csv"
        save_csv(profiles, output)
        print(f"Saved {len(profiles):,} player profiles to {output}")


if __name__ == "__main__":
    main()
