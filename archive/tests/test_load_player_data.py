"""Verify the player preparation command refreshes inputs before reading them."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd

from statistics_module.data_preparation.load_player_data import main


class LoadPlayerDataTest(unittest.TestCase):
    def test_refreshes_statistics_then_metadata_before_loading_csvs(self):
        calls = Mock()
        frame = pd.DataFrame({"season_year": [2025], "player_id": [1]})
        loader = SimpleNamespace(
            scouting_season_years=[2025], season_weights={2025: 1.0},
            load=calls.load, load_player_metadata=calls.load_player_metadata,
        )
        calls.load.return_value = [frame]
        calls.load_player_metadata.return_value = frame
        with patch("sys.argv", ["load_player_data.py"]), \
             patch("statistics_module.data_preparation.load_player_data.PlayersStatistics") as statistics, \
             patch("statistics_module.data_preparation.load_player_data.TeamsPlayers") as teams, \
             patch("statistics_module.data_preparation.load_player_data.CsvScoutingDataLoader", return_value=loader), \
             patch("statistics_module.data_preparation.load_player_data.aggregate_players_by_year", return_value=[frame]), \
             patch("statistics_module.data_preparation.load_player_data.aggregate_weighted_seasons", return_value=frame), \
             patch("statistics_module.data_preparation.load_player_data.add_player_metadata", side_effect=lambda stats, meta: stats), \
             patch("statistics_module.data_preparation.load_player_data.save_csv"), \
             patch("statistics_module.data_preparation.load_player_data.season_directory"), \
             patch("statistics_module.data_preparation.load_player_data.combined_directory"):
            calls.attach_mock(statistics.return_value.get_players_statistics, "refresh_statistics")
            calls.attach_mock(teams.return_value.get_teams_players, "refresh_metadata")
            main()

        self.assertEqual(
            calls.mock_calls[:4],
            [
                unittest.mock.call.refresh_statistics(),
                unittest.mock.call.refresh_metadata(),
                unittest.mock.call.load(),
                unittest.mock.call.load_player_metadata(),
            ],
        )

    def test_offline_does_not_refresh(self):
        with patch("sys.argv", ["load_player_data.py", "--offline"]), \
             patch("statistics_module.data_preparation.load_player_data.PlayersStatistics") as statistics, \
             patch("statistics_module.data_preparation.load_player_data.TeamsPlayers") as teams, \
             patch("statistics_module.data_preparation.load_player_data.CsvScoutingDataLoader") as loader:
            loader.return_value.load.return_value = []
            with self.assertRaises(FileNotFoundError):
                main()

        statistics.assert_not_called()
        teams.assert_not_called()


if __name__ == "__main__":
    unittest.main()
