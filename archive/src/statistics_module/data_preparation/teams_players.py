"""Import one combined table of configured competition teams and their players."""

from __future__ import annotations

import logging
import tomllib
from pathlib import Path

import pandas as pd
import requests
from .csv_cleaner import CsvCleaner
from .sofascore_requests import SofaScoreRequests

logger = logging.getLogger(__name__)


class TeamsPlayers:
    """Fetch current squads for teams found in the configured competitions."""

    base_url = "https://api.sofascore.com/api/v1"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 Chrome/126.0.0.0 Safari/537.36"
        )
    }

    def __init__(self, config_path: Path | None = None,
                 transport: str = "curl-http3") -> None:
        module_root = Path(__file__).resolve().parents[3]
        self.config_path = config_path or module_root / "config" / "competitions.toml"

        with self.config_path.open("rb") as config_file:
            config = tomllib.load(config_file)

        settings = config["settings"]
        self.competitions = config["competitions"]
        self.data_dir = module_root / settings["data_dir"]
        self.request_delay = float(settings["request_delay_seconds"])
        self.client = SofaScoreRequests(self.request_delay, transport=transport)
        self.filename_template = settings["player_statistics_filename"]
        self.scouting_season_years = self._validate_scouting_season_years(
            settings.get("scouting_season_years")
        )
        self.output_path = self.data_dir / "teams_players.csv"

    def get_teams_players(self) -> None:
        """Save player metadata for configured and statistics-discovered teams."""
        teams = self._get_configured_teams()
        statistics_teams = self._get_statistics_teams()
        additional_team_ids = sorted(set(statistics_teams) - set(teams))
        for team_id in additional_team_ids:
            teams[team_id] = statistics_teams[team_id]

        logger.info(
            "Added %s team(s) found in scouting statistics but not in the "
            "latest configured competition squads",
            len(additional_team_ids),
        )
        rows: list[dict] = []

        for team_id, team_data in teams.items():
            logger.info("Fetching players for %s (team id %s)", team_data["name"], team_id)
            try:
                players = self._get_team_players(team_id)
            except requests.HTTPError as error:
                if error.response is None or error.response.status_code != 404:
                    raise
                logger.warning("Skipped team %s because of HTTP error: %s", team_id, error)
                continue

            rows.extend(self._flatten_team_player(team_data, player) for player in players)

        if not rows:
            logger.warning("No team-player rows were available; no CSV was written")
            return

        frames = [self._load_existing_metadata(), pd.DataFrame(rows)]
        dataframe = pd.concat(
            [frame for frame in frames if not frame.empty],
            ignore_index=True,
        )
        duplicate_count = dataframe.duplicated(subset="player_id").sum()
        dataframe = dataframe.drop_duplicates(
            subset="player_id",
            keep="last",
        ).reset_index(drop=True)

        if duplicate_count:
            logger.info(
                "Removed %s duplicate player row(s) from overlapping team squads",
                duplicate_count,
            )

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        dataframe.to_csv(self.output_path, index=False)
        cleaned_cells = CsvCleaner.clean_integer_columns(self.output_path)
        logger.info("Saved %s team-player rows to %s", len(dataframe), self.output_path)
        if cleaned_cells:
            logger.info(
                "Normalized %s whole-number float value(s) in %s",
                cleaned_cells,
                self.output_path,
            )

    def _get_statistics_teams(self) -> dict[int, dict]:
        """Return teams present in configured scouting-season statistics files.

        Continental competitions can contain clubs outside the configured
        domestic leagues. Discovering teams from the actual input CSVs ensures
        those clubs are included in the metadata import as well.
        """
        selected_teams: dict[int, dict] = {}

        for season_year in self.scouting_season_years:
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

                statistics = pd.read_csv(
                    csv_path,
                    usecols=["team_id", "team_name"],
                ).dropna(subset=["team_id"])
                for team in statistics.drop_duplicates("team_id").itertuples(
                    index=False
                ):
                    team_id = int(team.team_id)
                    selected_teams.setdefault(
                        team_id,
                        {
                            "id": team_id,
                            "name": team.team_name,
                            "slug": None,
                            "short_name": None,
                            "name_code": None,
                        },
                    )

        logger.info(
            "Discovered %s unique team(s) in scouting statistics for seasons %s",
            len(selected_teams),
            self.scouting_season_years,
        )
        return selected_teams

    def _load_existing_metadata(self) -> pd.DataFrame:
        """Load existing rows so historical players survive later refreshes."""
        if not self.output_path.is_file():
            return pd.DataFrame()
        return pd.read_csv(self.output_path)

    def _get_configured_teams(self) -> dict[int, dict]:
        """Return unique teams from the latest season of every configured competition."""
        selected_teams: dict[int, dict] = {}

        for competition in self.competitions:
            tournament_id = int(competition["tournament_id"])
            logger.info("Starting competition: %s", competition["name"])

            try:
                teams = self._get_latest_teams(tournament_id)
            except requests.HTTPError as error:
                if error.response is None or error.response.status_code != 404:
                    raise
                logger.warning("Skipped %s because of HTTP error: %s", competition["name"], error)
                continue

            for team in teams:
                team_id = int(team["id"])
                selected_teams.setdefault(
                    team_id,
                    {
                        "id": team_id,
                        "name": team.get("name"),
                        "slug": team.get("slug"),
                        "short_name": team.get("shortName"),
                        "name_code": team.get("nameCode"),
                    },
                )


        return selected_teams

    def _get_latest_teams(self, tournament_id: int) -> list[dict]:
        """Get teams from SofaScore's latest listed season for a competition."""
        response = self.client.get(
            f"{self.base_url}/unique-tournament/{tournament_id}/seasons",
            headers=self.headers,
        )
        response.raise_for_status()
        seasons = response.json().get("seasons", [])
        if not seasons:
            logger.warning("No seasons were available for tournament id %s", tournament_id)
            return []

        return self._get_teams(tournament_id, int(seasons[0]["id"]))

    def _get_teams(self, tournament_id: int, season_id: int) -> list[dict]:
        response = self.client.get(
            f"{self.base_url}/unique-tournament/{tournament_id}/season/{season_id}/statistics/info",
            headers=self.headers,
        )
        response.raise_for_status()
        return response.json().get("teams", [])

    def _get_team_players(self, team_id: int) -> list[dict]:
        response = self.client.get(
            f"{self.base_url}/team/{team_id}/players",
            headers=self.headers,
        )
        response.raise_for_status()
        return [entry["player"] for entry in response.json().get("players", []) if "player" in entry]

    @staticmethod
    def _validate_scouting_season_years(value: object) -> list[int]:
        """Validate the shared scouting season configuration."""
        if not isinstance(value, list) or not value:
            raise ValueError("scouting_season_years must be a non-empty list")
        if any(isinstance(year, bool) or not isinstance(year, int) for year in value):
            raise ValueError("scouting_season_years must contain only integers")
        if len(value) != len(set(value)):
            raise ValueError("scouting_season_years cannot contain duplicates")
        if value != sorted(value):
            raise ValueError(
                "scouting_season_years must be ordered from oldest to newest"
            )
        return value.copy()

    @staticmethod
    def _flatten_team_player(team_data: dict, player: dict) -> dict:
        """Create a CSV row containing source, team, and player bio fields."""
        current_team = player.get("team") or {}
        team_country = current_team.get("country", {})
        player_country = player.get("country", {})

        return {
            "team_id": current_team.get("id", team_data["id"]),
            "team_name": current_team.get("name", team_data["name"]),
            "team_slug": current_team.get("slug", team_data["slug"]),
            "team_short_name": current_team.get(
                "shortName", team_data["short_name"]
            ),
            "team_name_code": current_team.get("nameCode", team_data["name_code"]),
            "team_country_name": team_country.get("name"),
            "team_country_alpha2": team_country.get("alpha2"),
            "team_country_alpha3": team_country.get("alpha3"),
            "player_id": player.get("id"),
            "player_name": player.get("name"),
            "player_first_name": player.get("firstName"),
            "player_last_name": player.get("lastName"),
            "player_slug": player.get("slug"),
            "player_short_name": player.get("shortName"),
            "player_position": player.get("position"),
            "player_jersey_number": player.get("jerseyNumber") or player.get("shirtNumber"),
            "player_date_of_birth": player.get("dateOfBirth"),
            "player_height_cm": player.get("height"),
            "player_weight_kg": player.get("weight"),
            "player_preferred_foot": player.get("preferredFoot"),
            "player_country_name": player_country.get("name"),
            "player_country_alpha2": player_country.get("alpha2"),
            "player_country_alpha3": player_country.get("alpha3"),
            "player_market_value": player.get("proposedMarketValue"),
            "player_contract_until_timestamp": player.get("contractUntilTimestamp"),
        }

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    TeamsPlayers().get_teams_players()
