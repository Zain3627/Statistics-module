"""Verify that a denied request still publishes heatmaps already cached."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from statistics_module.data_preparation.load_heatmaps import main


class LoadHeatmapsTest(unittest.TestCase):
    def test_forbidden_collection_merges_completed_and_partial_cache(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            season = root / "2025"
            combined = root / "2025-2026"
            season.mkdir()
            combined.mkdir()
            for directory in (season, combined):
                pd.DataFrame({"player_id": [123]}).to_csv(
                    directory / "player_prepared.csv", index=False,
                )
            pd.DataFrame({"event_id": [55], "players_with_heatmaps": [1]}).to_csv(
                season / "last_season_heatmap_matches.csv", index=False,
            )
            partial = pd.DataFrame({"event_id": [56], "players_with_heatmaps": [1]})

            class FakeHeatmaps:
                def summarize_players(self, player_ids, event_ids):
                    self_event_ids = event_ids
                    self.assert_event_ids(self_event_ids)
                    return pd.DataFrame({
                        "player_id": player_ids.tolist(),
                        "heatmap_matches": [2], "heatmap_points": [4],
                    })

                @staticmethod
                def assert_event_ids(event_ids):
                    if event_ids != {55, 56}:
                        raise AssertionError(event_ids)

            with patch("sys.argv", ["load_heatmaps.py"]), \
                 patch("statistics_module.data_preparation.load_heatmaps.CsvScoutingDataLoader",
                       return_value=SimpleNamespace(scouting_season_years=[2025])), \
                 patch("statistics_module.data_preparation.load_heatmaps.collection_season_year", return_value=2025), \
                 patch("statistics_module.data_preparation.load_heatmaps.season_directory", return_value=season), \
                 patch("statistics_module.data_preparation.load_heatmaps.combined_directory", return_value=combined), \
                 patch("statistics_module.data_preparation.load_heatmaps.collect", side_effect=PermissionError("403")), \
                 patch("statistics_module.data_preparation.load_heatmaps.HeatmapLoader", return_value=FakeHeatmaps()), \
                 patch("statistics_module.data_preparation.load_heatmaps.cached_partial_matches", return_value=partial):
                main()

            self.assertEqual(pd.read_csv(season / "player_prepared.csv")["heatmap_matches"].tolist(), [2])
            self.assertEqual(pd.read_csv(combined / "player_prepared.csv")["heatmap_matches"].tolist(), [2])
            self.assertEqual(pd.read_csv(season / "cached_partial_heatmap_matches.csv")["event_id"].tolist(), [56])


if __name__ == "__main__":
    unittest.main()
