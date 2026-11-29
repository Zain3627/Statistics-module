"""Import detailed player statistics for all configured competitions and seasons."""

from __future__ import annotations

import logging
import tomllib
from pathlib import Path

import pandas as pd
import requests
from .csv_cleaner import CsvCleaner
from .sofascore_requests import SofaScoreRequests

logger = logging.getLogger(__name__)


class PlayersStatistics:
    """Fetch, flatten, and store SofaScore player statistics."""

    base_url = "https://api.sofascore.com/api/v1"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 Chrome/126.0.0.0 Safari/537.36"
        )
    }

    def __init__(
        self,
        seasons: list[int] | None = None,
        config_path: Path | None = None,
        transport: str = "curl-http3",
    ) -> None:
        module_root = Path(__file__).resolve().parents[3]
        self.config_path = config_path or module_root / "config" / "competitions.toml"

        with self.config_path.open("rb") as config_file:
            self.config = tomllib.load(config_file)

        self.settings = self.config["settings"]
        self.competitions = self.config["competitions"]
        self.data_dir = module_root / self.settings["data_dir"]
        self.page_limit = int(self.settings["page_limit"])
        self.request_delay = float(self.settings["request_delay_seconds"])
        self.client = SofaScoreRequests(self.request_delay, transport=transport)
        self.detailed_fields = list(self.settings["detailed_fields"])
        self.filename_template = self.settings["player_statistics_filename"]
        selected_seasons = (
            self.settings.get("scouting_season_years")
            if seasons is None
            else seasons
        )
        if (
            not isinstance(selected_seasons, list)
            or not selected_seasons
            or any(
                isinstance(year, bool) or not isinstance(year, int)
                for year in selected_seasons
            )
        ):
            raise ValueError("seasons must be a non-empty list of integers")
        self.seasons = set(selected_seasons)

    def get_players_statistics(self) -> None:
        """Import every season for every competition in the configuration."""
        for competition in self.competitions:
            self._import_competition(competition)

    def _import_competition(self, competition: dict) -> None:
        name = competition["name"]
        tournament_id = int(competition["tournament_id"])
        logger.info("Starting competition: %s", name)

        for season in self._get_seasons(tournament_id):
            season_id = int(season["id"])
            season_label = str(season["year"])
            logger.info("Fetching %s (season id %s)", season_label, season_id)

            try:
                rows = self._get_player_statistics(tournament_id, season_id)
            except requests.HTTPError as error:
                if error.response is None or error.response.status_code != 404:
                    raise
                logger.warning("Skipped %s because of HTTP error: %s", season_label, error)
                continue

            if not rows:
                logger.warning("Skipped %s because no player statistics were available", season_label)
                continue

            dataframe = pd.DataFrame(self._flatten_row(row) for row in rows)
            output_path = self._output_path(competition, season_label)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            dataframe.to_csv(output_path, index=False)
            cleaned_cells = CsvCleaner.clean_integer_columns(output_path)
            logger.info("Saved %s players to %s", len(dataframe), output_path)
            if cleaned_cells:
                logger.info(
                    "Normalized %s whole-number float value(s) in %s",
                    cleaned_cells,
                    output_path,
                )

    def _get_seasons(self, tournament_id: int) -> list[dict]:
        response = self.client.get(
            f"{self.base_url}/unique-tournament/{tournament_id}/seasons",
            headers=self.headers,
        )
        response.raise_for_status()
        available_seasons = response.json().get("seasons", [])
        return [
            season
            for season in available_seasons
            if self._season_start_year(str(season["year"])) in self.seasons
        ]

    def _get_player_statistics(self, tournament_id: int, season_id: int) -> list[dict]:
        rows: list[dict] = []
        offset = 0

        while True:
            response = self.client.get(
                f"{self.base_url}/unique-tournament/{tournament_id}/season/{season_id}/statistics",
                params={
                    "limit": self.page_limit,
                    "order": "-rating",
                    "offset": offset,
                    "accumulation": "total",
                    "fields": ",".join(self.detailed_fields),
                    "filters": "",
                },
                headers=self.headers,
            )
            response.raise_for_status()
            payload = response.json()
            rows.extend(payload.get("results", []))

            if payload.get("page", 0) >= payload.get("pages", 0):
                break

            offset += self.page_limit

        return rows

    @staticmethod
    def _flatten_row(row: dict) -> dict:
        player = row.get("player", {})
        team = row.get("team", {})
        flattened = {
            "player_id": player.get("id"),
            "player_name": player.get("name"),
            "player_slug": player.get("slug"),
            "player_position": player.get("position"),
            "team_id": team.get("id"),
            "team_name": team.get("name"),
        }
        flattened.update({key: value for key, value in row.items() if key not in {"player", "team"}})
        return flattened

    def _output_path(self, competition: dict, season_label: str) -> Path:
        filename = self.filename_template.format(
            file_prefix=competition["file_prefix"],
            season=self._season_slug(season_label),
            slug=competition["slug"],
        )
        return self.data_dir / competition["slug"] / filename

    @staticmethod
    def _season_slug(season_label: str) -> str:
        years = season_label.split("/")
        if len(years) == 2:
            return f"{years[0][-2:]}_{years[1][-2:]}"
        return season_label.replace("/", "_")

    @staticmethod
    def _season_start_year(season_label: str) -> int:
        start_year = season_label.split("/", maxsplit=1)[0]
        return int(f"20{start_year}") if len(start_year) == 2 else int(start_year)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    # Uses scouting_season_years from competitions.toml by default.
    PlayersStatistics().get_players_statistics()
