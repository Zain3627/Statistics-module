import json
import tempfile
import unittest
from dataclasses import replace
from datetime import date
from pathlib import Path
from unittest import mock

import pandas as pd

from statistics_module import config as config_module
from statistics_module.config import last_finished_start_year, load_config, snake_case
from statistics_module.db import football
from statistics_module.pipelines import historical_stats as pipeline
from statistics_module.pipelines import stats_common as common
from statistics_module.sofascore import flatten_statistics_row, season_start_year


class ConfigTests(unittest.TestCase):
    def test_config_loads_historical_competitions(self):
        config = load_config()
        slugs = {c.slug for c in config.historical.competitions}
        self.assertEqual(config.historical.first_year, 2022)
        self.assertEqual(len(slugs), 15)
        self.assertIn("botola_pro", slugs)
        self.assertIn("algerian_ligue_1", slugs)
        self.assertEqual(len(config.settings.detailed_fields), 112)
        self.assertEqual(config.excluded_clubs[2025]["ligue_1"], {"Saint-Étienne", "Rodez AF"})

    def test_last_finished_start_year(self):
        self.assertEqual(last_finished_start_year(date(2026, 11, 28)), 2025)
        self.assertEqual(last_finished_start_year(date(2027, 3, 1)), 2025)
        self.assertEqual(last_finished_start_year(date(2027, 7, 1)), 2026)

    def test_snake_case(self):
        self.assertEqual(snake_case("accurateLongBalls"), "accurate_long_balls")
        self.assertEqual(snake_case("goalsConcededInsideTheBox"), "goals_conceded_inside_the_box")


class SofaScoreHelpersTests(unittest.TestCase):
    def test_season_start_year(self):
        self.assertEqual(season_start_year("25/26"), 2025)
        self.assertEqual(season_start_year("2025/2026"), 2025)
        self.assertEqual(season_start_year("2026"), 2026)

    def test_flatten(self):
        row = {"player": {"id": 1, "name": "A", "slug": "a"}, "team": {"id": 9, "name": "T"}, "goals": 3}
        self.assertEqual(flatten_statistics_row(row),
                         {"player_id": 1, "player_name": "A", "player_slug": "a", "team_id": 9, "team_name": "T", "goals": 3})

    def test_seasons_by_start_year_keeps_first(self):
        seasons = [{"id": 2, "year": "25/26"}, {"id": 1, "year": "25/26"}, {"id": 3, "year": "bad"}]
        self.assertEqual(common.seasons_by_start_year(seasons), {2025: {"id": 2, "label": "25/26"}})


class CleaningTests(unittest.TestCase):
    def test_whole_float_columns_become_integers(self):
        frame = pd.DataFrame({"a": [1.0, None, 3.0], "b": [7.5, 6.0, None]})
        cleaned = common.clean_statistics(frame)
        self.assertEqual(str(cleaned["a"].dtype), "Int64")
        self.assertEqual(cleaned["b"].dtype.kind, "f")

    def test_prepare_rejects_fractional_integer_column(self):
        frame = pd.DataFrame({"player_id": [1], "player_name": ["A"], "team_id": [2], "team_name": ["T"], "goals": [1.5]})
        with self.assertRaises(ValueError):
            football.prepare_stats_frame(frame, {"goals": "integer"})

    def test_prepare_renames_drops_duplicates_and_missing_ids(self):
        frame = pd.DataFrame({
            "player_id": [1, 1, None], "player_name": ["A", "A", "B"], "player_slug": ["a", "a", "b"],
            "team_id": [2, 2, 3], "team_name": ["T", "T", "U"], "keyPasses": [4, 4, 1], "rating": [7.1, 7.1, 6.0],
        })
        prepared, dropped = football.prepare_stats_frame(frame, {"key_passes": "integer", "rating": "numeric",
                                                                 "top_speed": "numeric"})
        self.assertEqual(dropped, 2)
        self.assertEqual(prepared.loc[0, "key_passes"], 4)
        self.assertTrue(pd.isna(prepared.loc[0, "top_speed"]))
        self.assertEqual(prepared.loc[0, "player_source_id"], 1)


def _config(data_dir: Path):
    config = load_config()
    competitions = tuple(c for c in config.historical.competitions if c.slug in {"premier_league", "ligue_1"})
    return replace(config, settings=replace(config.settings, data_dir=data_dir),
                   historical=replace(config.historical, competitions=competitions))


class PipelineFlowTests(unittest.TestCase):
    """run() with a fake database layer and a fake SofaScore client."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.data = Path(self.folder.name)
        self.config = _config(self.data)
        self.connection = mock.MagicMock()
        self.client = mock.MagicMock()
        self.client.seasons.return_value = [{"id": 501, "year": "24/25"}, {"id": 400, "year": "23/24"}]
        self.client.statistics_page.return_value = {"page": 1, "pages": 1, "results": [
            {"player": {"id": 1, "name": "A", "slug": "a"}, "team": {"id": 9, "name": "Saint-Étienne"}, "goals": 1.0},
            {"player": {"id": 2, "name": "B", "slug": "b"}, "team": {"id": 8, "name": "PSG"}, "goals": 2.0},
        ]}
        self.loads = []
        patches = [
            mock.patch.object(football, "competitions_by_slug", return_value={
                "premier_league": football.DbCompetition(1, "premier_league", 17),
                "ligue_1": football.DbCompetition(2, "ligue_1", 34)}),
            mock.patch.object(football, "loaded_competition_seasons", return_value={(1, 2023), (1, 2024)}),
            mock.patch.object(football, "upsert_competition_season", side_effect=lambda *a, **k: 77),
            mock.patch.object(football, "load_competition_season_stats", side_effect=self._load),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def tearDown(self):
        self.folder.cleanup()

    def _load(self, connection, season_id, frame, captured_at):
        self.loads.append((season_id, frame))
        return football.LoadCounts(rows=len(frame), new_teams=1, new_players=len(frame), skipped_rows=0)

    def test_skips_loaded_downloads_missing_and_reuses_files(self):
        existing = common.raw_stats_path(self.data, 2023, "ligue_1")
        existing.parent.mkdir(parents=True)
        pd.DataFrame({"player_id": [5], "player_name": ["E"], "player_slug": ["e"], "team_id": [8],
                      "team_name": ["PSG"], "goals": [0]}).to_csv(existing, index=False)

        outcomes = pipeline.run(self.connection, self.config, [2023, 2024], client_factory=lambda: self.client)
        status = {(o.competition, o.year): o.status for o in outcomes}

        self.assertEqual(status[("premier_league", 2023)], "already in database")
        self.assertEqual(status[("premier_league", 2024)], "already in database")
        self.assertEqual(status[("ligue_1", 2023)], "loaded from file")
        self.assertEqual(status[("ligue_1", 2024)], "downloaded and loaded")
        # Premier League never touched SofaScore; Ligue 1 needed one seasons call and one download.
        self.client.seasons.assert_called_once_with(34)
        self.client.statistics_page.assert_called_once()
        self.assertEqual(self.client.statistics_page.call_args.args[:2], (34, 501))
        # the page checkpoint is removed once the file is saved
        self.assertFalse(common.page_cache_dir(self.data, "historical", 2024, "ligue_1").exists())
        saved = common.raw_stats_path(self.data, 2024, "ligue_1")
        self.assertTrue(saved.is_file())
        self.assertEqual(str(pd.read_csv(saved)["goals"].dtype), "int64")
        cache = json.loads(common.seasons_cache_path(self.data, "ligue_1").read_text())
        self.assertEqual(cache[0]["id"], 501)

    def test_excluded_clubs_are_dropped(self):
        pipeline.run(self.connection, self.config, [2024], ["ligue_1"], client_factory=lambda: self.client)
        config = replace(self.config, excluded_clubs={2024: {"ligue_1": frozenset({"Saint-Étienne"})}})
        self.loads.clear()
        common.raw_stats_path(self.data, 2024, "ligue_1").unlink()
        pipeline.run(self.connection, config, [2024], ["ligue_1"], client_factory=lambda: self.client)
        self.assertEqual(list(self.loads[0][1]["team_name"]), ["PSG"])

    def test_offline_never_calls_sofascore(self):
        outcomes = pipeline.run(self.connection, self.config, [2024], ["ligue_1"], offline=True,
                                client_factory=lambda: self.client)
        self.client.seasons.assert_not_called()
        self.assertEqual(outcomes[0].status, "season id unknown (offline, no cache)")

    def test_cached_seasons_avoid_second_call(self):
        pipeline.run(self.connection, self.config, [2024], ["ligue_1"], client_factory=lambda: self.client)
        football.loaded_competition_seasons.return_value = set()
        pipeline.run(self.connection, self.config, [2024], ["ligue_1"], client_factory=lambda: self.client)
        self.client.seasons.assert_called_once()

    def test_unseeded_competition_stops(self):
        football.competitions_by_slug.return_value = {}
        with self.assertRaises(SystemExit):
            pipeline.run(self.connection, self.config, [2024], client_factory=lambda: self.client)

    def test_unfinished_year_is_refused(self):
        with mock.patch.object(pipeline, "last_finished_start_year", return_value=2025):
            self.assertEqual(pipeline.target_years(self.config, None), [2022, 2023, 2024, 2025])
            with self.assertRaises(SystemExit):
                pipeline.target_years(self.config, [2026])


if __name__ == "__main__":
    unittest.main()
