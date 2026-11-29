"""CSV input boundary for scouting data preparation."""

import tomllib
import math
from pathlib import Path

import pandas as pd


class CsvScoutingDataLoader:
    """Load player statistics from competition-season CSV files."""

    def __init__(self) -> None:
        """Initialize the loader from the competition configuration file.

        Returns:
            None.
        """
        module_root = Path(__file__).resolve().parents[3]
        config_path = module_root / "config" / "competitions.toml"

        with config_path.open("rb") as config_file:
            config = tomllib.load(config_file)

        settings = config["settings"]
        self.data_dir = module_root / settings["data_dir"]
        self.filename_template = settings["player_statistics_filename"]
        self.competitions = config["competitions"]
        self.scouting_season_years = _validate_scouting_season_years(
            settings.get("scouting_season_years")
        )
        configured_weights = settings.get("season_weights", {})
        if not isinstance(configured_weights, dict):
            raise ValueError("season_weights must be a table keyed by season start year")
        if set(configured_weights) != {str(year) for year in self.scouting_season_years}:
            raise ValueError("season_weights must define exactly the configured scouting seasons")
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0
            for value in configured_weights.values()
        ):
            raise ValueError("season_weights must contain finite nonnegative numbers")
        self.season_weights = {
            year: float(configured_weights[str(year)])
            for year in self.scouting_season_years
        }

    def load_player_metadata(self) -> pd.DataFrame:
        """Load the player and team metadata table.

        Returns:
            One row per player containing identity, team, position, physical,
            nationality, market-value, and contract metadata.
        """
        metadata = pd.read_csv(self.data_dir / "teams_players.csv")
        return metadata.drop_duplicates(
            subset="player_id",
            keep="last",
        ).reset_index(drop=True)

    def load(self, years: list[int] | None = None) -> list[pd.DataFrame]:
        """Return one DataFrame for each CSV belonging to a requested season.

        ``years`` contains the starting year of a season. For example, ``2023``
        selects files whose season suffix is ``23_24``. Files from different
        competitions remain separate so a later aggregation step can choose how
        to combine them.

        Args:
            years: Starting years of the seasons to load. For example, ``2023``
                represents the 2023-2024 season. When omitted, the shared
                ``scouting_season_years`` configuration is used.

        Returns:
            One DataFrame per available competition-season CSV. Each DataFrame
            contains the original player statistics plus ``season_year`` and
            ``competition`` columns.
        """
        selected_years = (
            self.scouting_season_years
            if years is None
            else _validate_scouting_season_years(years)
        )
        dataframes: list[pd.DataFrame] = []

        for season_year in selected_years:
            season = f"{season_year % 100:02d}_{(season_year + 1) % 100:02d}"

            for competition in self.competitions:
                csv_path = (
                    self.data_dir
                    / competition["slug"]
                    / self.filename_template.format(
                        file_prefix=competition["file_prefix"],
                        season=season,
                        slug=competition["slug"],
                    )
                )
                if not csv_path.is_file():
                    continue

                dataframe = pd.read_csv(csv_path)
                provenance = pd.DataFrame(
                    {
                        "season_year": season_year,
                        "competition": competition["slug"],
                    },
                    index=dataframe.index,
                )
                dataframes.append(pd.concat([dataframe, provenance], axis="columns"))

        return dataframes


def save_csv(dataframe: pd.DataFrame, output_path: Path) -> None:
    """Save a prepared scouting DataFrame to a CSV file.

    Args:
        dataframe: Prepared player data to save.
        output_path: Destination path for the CSV file.

    Returns:
        None.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(output_path, index=False)


def _validate_scouting_season_years(value: object) -> list[int]:
    """Return a validated, ascending list of unique season start years."""
    if not isinstance(value, list) or not value:
        raise ValueError("scouting_season_years must be a non-empty list")
    if any(isinstance(year, bool) or not isinstance(year, int) for year in value):
        raise ValueError("scouting_season_years must contain only integers")
    if len(value) != len(set(value)):
        raise ValueError("scouting_season_years cannot contain duplicates")
    if value != sorted(value):
        raise ValueError("scouting_season_years must be ordered from oldest to newest")
    return value.copy()
