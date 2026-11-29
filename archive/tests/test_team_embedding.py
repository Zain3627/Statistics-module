"""Checks for the independent competition-season team embedding pipeline."""

import csv
import tempfile
import unittest
from pathlib import Path

from statistics_module.team_embedding.features import FEATURES, features
from statistics_module.team_embedding.pipeline import (
    build_season, goalkeeper, positions_by_id, supplement_positions, sum_counts, write_rows,
)


class TeamEmbeddingTests(unittest.TestCase):
    def test_catalogue_has_all_approved_features_without_exclusions(self):
        self.assertEqual(len(FEATURES), 123)
        self.assertEqual(len(FEATURES), len(set(FEATURES)))
        self.assertNotIn("direct_red_cards_per_match", FEATURES)
        self.assertNotIn("penalty_conversion", FEATURES)

    def test_rates_use_summed_counts_and_club_matches(self):
        counts = dict(totalPasses=100, accuratePasses=75, touches=125, goals=5,
                      penaltyGoals=1, totalShots=20, aerialLost=4, duelLost=10,
                      totalDuelsWon=12, groundDuelsWon=8, aerialDuelsWon=4)
        result = features(counts, 5, "ALL")
        self.assertEqual(result["passes_per_match"], 20)
        self.assertEqual(result["pass_completion_rate"], 0.75)
        self.assertEqual(result["non_penalty_goals_per_match"], 0.8)
        self.assertEqual(result["ground_duel_win_rate"], 8 / 14)
        self.assertEqual(result["aerial_duels_contested_per_match"], 8 / 5)

    def test_blank_expected_values_are_zero_only_without_opportunities(self):
        base = dict(_position="F", totalShots="3", expectedGoals="0.4",
                    totalAttemptAssist="2", expectedAssists="0.1")
        no_shots = dict(base, totalShots="0", expectedGoals="", totalAttemptAssist="0", expectedAssists="")
        counts = sum_counts([base, no_shots])
        self.assertAlmostEqual(counts["expectedGoals"], 0.4)
        self.assertAlmostEqual(counts["expectedAssists"], 0.1)
        # A blank with real opportunities is unknown, so the team total stays unknown.
        unknown = dict(base, expectedGoals="", expectedAssists="")
        counts = sum_counts([base, unknown])
        self.assertIsNone(counts["expectedGoals"])
        self.assertIsNone(counts["expectedAssists"])

    def test_goalkeeper_counts_exclude_outfield_conceded_fields(self):
        players = [dict(_position="G", goalsConceded="2", saves="5"),
                   dict(_position="D", goalsConceded="9", saves="0")]
        totals = sum_counts(players)
        self.assertEqual(totals["goalsConceded"], 2)
        self.assertEqual(totals["saves"], 5)
        self.assertEqual(features(totals, 2, "D")["save_rate"], None)

    def test_supplement_is_created_and_preserves_verified_positions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "players_position.csv"
            source = [dict(player_id="10", player_name="A"),
                      dict(player_id="11", player_name="B")]
            supplement_positions(path, source, {"11": "D"})
            with path.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row["player_id"] for row in rows], ["10"])
            rows[0]["player_position"] = "G"
            rows[0]["source_url"] = "https://example.org/player/10"
            write_rows(path, rows, list(rows[0]))
            self.assertEqual(supplement_positions(path, source, {"11": "D"})["10"], "G")

    def test_keep_source_club_even_when_metadata_is_different(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "teams_players.csv"
            write_rows(path, [dict(player_id="10", team_id="current_team", player_position="G")],
                       ["player_id", "team_id", "player_position"])
            pos = positions_by_id(path)
            historical = dict(player_id="10", team_id="old_team", saves="3")
            self.assertEqual(pos[historical["player_id"]], "G")
            self.assertEqual(historical["team_id"], "old_team")
            self.assertTrue(goalkeeper(historical, pos["10"]))

    def test_build_season_preserves_historical_club_and_marks_unknown_position(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config").mkdir()
            (root / "config/competitions.toml").write_text(
                '[settings]\n'
                'data_dir = "data"\n'
                'player_statistics_filename = "{file_prefix}_{season}_players.csv"\n'
                'scouting_season_years = [2025]\n'
                'team_embedding_completed_seasons = [2025]\n'
                '[settings.team_embedding_matches]\n'
                'premier_league = 2\n'
                '[[competitions]]\nname = "Premier League"\n'
                'slug = "premier_league"\nfile_prefix = "PL"\n', encoding="utf-8",
            )
            source = root / "data/premier_league/PL_25_26_players.csv"
            write_rows(source, [
                dict(player_id="10", player_name="Keeper", team_id="historic", team_name="Historic Club",
                     matchesStarted="2", appearances="2", minutesPlayed="180", saves="4", totalPasses="20"),
                dict(player_id="11", player_name="Outfield", team_id="historic", team_name="Historic Club",
                     matchesStarted="2", appearances="2", minutesPlayed="180", saves="0", totalPasses="30"),
            ], ["player_id", "player_name", "team_id", "team_name", "matchesStarted",
                "appearances", "minutesPlayed", "saves", "totalPasses"])
            metadata = root / "current.csv"
            write_rows(metadata, [dict(player_id="10", team_id="new_club", player_position="G")],
                       ["player_id", "team_id", "player_position"])
            whole, positional = build_season(2025, root, metadata)
            team = next(row for row in whole if row["entity_type"] == "team")
            league = next(row for row in whole if row["entity_type"] == "league")
            self.assertEqual((team["entity_id"], team["matches_played"]), ("historic", 2))
            self.assertEqual(team["passes_per_match"], 25)
            self.assertEqual(league["passes_per_match"], 25)
            self.assertEqual(team["missing_position_players"], 1)
            self.assertEqual([row["position"] for row in positional], ["G", "G"])
            self.assertEqual(team["match_count_verification"], "completed_schedule")
            self.assertTrue((root / "data/processed/2025/players_position.csv").is_file())

    def test_completed_schedule_replaces_transfer_inflated_keeper_starts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config").mkdir()
            (root / "config/competitions.toml").write_text(
                '[settings]\n'
                'data_dir = "data"\n'
                'player_statistics_filename = "{file_prefix}_{season}_players.csv"\n'
                'scouting_season_years = [2025]\n'
                'team_embedding_completed_seasons = [2025]\n'
                '[settings.team_embedding_matches]\n'
                'premier_league = 2\n'
                '[settings.team_embedding_excluded_clubs."2025".premier_league]\n'
                'names = ["Leaked Club"]\n'
                '[[competitions]]\nname = "Premier League"\n'
                'slug = "premier_league"\nfile_prefix = "PL"\n', encoding="utf-8",
            )
            fields = ["player_id", "player_name", "team_id", "team_name", "matchesStarted",
                      "appearances", "minutesPlayed", "saves", "totalPasses"]
            write_rows(root / "data/premier_league/PL_25_26_players.csv", [
                # The keeper's export row also holds starts from his previous club.
                dict(player_id="10", player_name="Keeper", team_id="a", team_name="Club A",
                     matchesStarted="3", appearances="3", minutesPlayed="270", saves="4", totalPasses="20"),
                dict(player_id="11", player_name="Outfield", team_id="a", team_name="Club A",
                     matchesStarted="2", appearances="2", minutesPlayed="180", saves="0", totalPasses="20"),
                dict(player_id="12", player_name="Leak", team_id="z", team_name="Leaked Club",
                     matchesStarted="0", appearances="1", minutesPlayed="10", saves="0", totalPasses="1"),
            ], fields)
            metadata = root / "current.csv"
            write_rows(metadata, [dict(player_id="10", team_id="a", player_position="G"),
                                  dict(player_id="11", team_id="a", player_position="D"),
                                  dict(player_id="12", team_id="z", player_position="D")],
                       ["player_id", "team_id", "player_position"])
            whole, _ = build_season(2025, root, metadata)
            teams = [row for row in whole if row["entity_type"] == "team"]
            league = next(row for row in whole if row["entity_type"] == "league")
            self.assertEqual([row["entity_id"] for row in teams], ["a"])
            self.assertEqual(teams[0]["matches_played"], 2)
            self.assertEqual(teams[0]["passes_per_match"], 20)
            self.assertIn("gk_starts_3_vs_matches_2", teams[0]["match_count_warnings"])
            self.assertEqual(league["excluded_team_ids"], "z")


if __name__ == "__main__":
    unittest.main()
