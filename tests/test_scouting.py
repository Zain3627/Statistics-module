import re
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from statistics_module import config as config_module
from statistics_module.config import load_config, snake_case
from statistics_module.scouting import encoders
from statistics_module.scouting.build import (
    SAMPLE_COLUMNS, STATS_SAMPLE_COLUMNS, STORED_SAMPLE_COLUMNS, build_cohort, centre, fix_zero_shot_players, main_club_rows, sample_column_name,
)
from statistics_module.scouting.team_profiles import build_profiles, team_styles

ROOT = Path(__file__).resolve().parents[1]


class ConfigTests(unittest.TestCase):
    def test_scouting_section(self):
        scouting = load_config().scouting
        self.assertEqual(scouting.season, 2026)
        self.assertEqual(len(scouting.leagues), 8)
        self.assertGreater(scouting.min_minutes, 0)  # tuned in the config (450 in 2025)

    def test_season_formats(self):
        self.assertEqual(config_module.season_start_year_from_config(26), 2026)
        self.assertEqual(config_module.season_start_year_from_config(2026), 2026)
        with self.assertRaises(ValueError):
            config_module.season_start_year_from_config(1999)

    def test_non_domestic_league_rejected(self):
        competitions = load_config().historical.competitions
        with self.assertRaises(ValueError):
            config_module._scouting({"season": 26, "leagues": ["uefa_champions_league"]}, competitions)


class SchemaTests(unittest.TestCase):
    def test_no_split_column_and_migration_exists(self):
        sql = (ROOT / "db/schema.sql").read_text()
        block = re.search(r"create table public.scouting_players \((.*?)\n\);", sql, re.S).group(1)
        self.assertNotIn("split", block)
        self.assertIn("drop column if exists split", (ROOT / "db/migrations/001_drop_scouting_split.sql").read_text())

    def test_sample_columns_match_table(self):
        sql = (ROOT / "db/schema.sql").read_text()
        block = re.search(r"create table public.scouting_players \((.*?)\n\);", sql, re.S).group(1)
        stats = re.search(r"create table public.player_competition_season_stats \((.*?)\n\);", sql, re.S).group(1)
        self.assertEqual(sorted(STORED_SAMPLE_COLUMNS + STATS_SAMPLE_COLUMNS), SAMPLE_COLUMNS)
        for source in STORED_SAMPLE_COLUMNS:  # sums of two statistics: stored on the scouting row
            self.assertIn(f"  {sample_column_name(source)} double precision", block)
        for source in STATS_SAMPLE_COLUMNS:  # a single statistic: read from the statistics row
            self.assertNotIn(sample_column_name(source), block)
            self.assertIn(f"  {snake_case(source)} ", stats)
        self.assertEqual(sample_column_name("_aerial_duels"), "sample_aerial_duels")
        self.assertEqual(sample_column_name("totalPasses"), "sample_total_passes")

    def test_scouting_players_extends_stats_without_shared_columns(self):
        sql = (ROOT / "db/schema.sql").read_text()
        block = re.search(r"create table public.scouting_players \((.*?)\n\);", sql, re.S).group(1)
        stats = re.search(r"create table public.player_competition_season_stats \((.*?)\n\);", sql, re.S).group(1)
        column = re.compile(r"^  ([a-z_0-9]+) ", re.M)
        keys = {"player_id", "team_id", "competition_season_id", "primary", "constraint"}
        shared = (set(column.findall(block)) & set(column.findall(stats))) - keys
        self.assertEqual(shared, set())
        self.assertNotIn("start_year", block)
        self.assertIn("primary key (player_id, team_id, competition_season_id)", block)
        self.assertIn("references public.player_competition_season_stats (player_id, team_id, competition_season_id)",
                      block)


class ModelFilesTests(unittest.TestCase):
    def test_models_live_next_to_the_code(self):
        for name in ("ae3", "ae3b", "t4"):
            self.assertTrue((encoders.MODELS_DIR / f"{name}.pt").is_file())
            self.assertTrue((encoders.MODELS_DIR / f"{name}.json").is_file())

    def test_team_encoder_shapes_and_unit_length(self):
        columns = encoders.settings("t4")["preprocessing"]["feature_columns"]
        profiles = pd.DataFrame([{c: 1.0 for c in columns}, {c: np.nan for c in columns}])
        self.assertEqual(encoders.team_inputs(profiles).shape, (2, 3 * len(columns)))
        vectors = encoders.encode_teams(profiles)
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)

    def test_global_trait_level_formula(self):
        params = {"x": {"sample_column": "n", "raw_median": 1.0, "opportunity_prior_q25": 10.0,
                        "adjusted_median": 1.0, "adjusted_scale": 0.5}}
        frame = pd.DataFrame({"raw_x": [2.0, np.nan], "n": [10.0, 5.0]})
        levels = encoders.global_trait_levels(frame, params)["trait_level_x"]
        # adjusted = 0.5*2 + 0.5*1 = 1.5 -> robust 1.0 -> 50 + 50 tanh(1)
        self.assertAlmostEqual(levels.iloc[0], 50 + 50 * np.tanh(1.0))
        self.assertTrue(np.isnan(levels.iloc[1]))


def _row(player, team, minutes, apps, competition="liga", **stats):
    base = {"player_id": str(player), "player_name": f"P{player}", "team_id": str(team), "team_name": f"T{team}",
            "competition": competition, "minutesPlayed": minutes, "appearances": apps, "matchesStarted": apps}
    base.update(stats)
    return base


class CohortTests(unittest.TestCase):
    def test_main_club_is_most_minutes(self):
        rows = pd.DataFrame([_row(1, 10, 300, 5), _row(1, 20, 900, 10), _row(2, 10, 500, 8)])
        chosen = main_club_rows(rows).set_index("player_id")
        self.assertEqual(chosen.loc["1", "team_id"], "20")
        self.assertEqual(chosen.loc["1", "domestic_rows"], 2)

    def test_statuses(self):
        rows = pd.DataFrame([_row(1, 10, 900, 10), _row(2, 10, 100, 2), _row(3, 10, 900, 10), _row(4, 99, 900, 10)])
        whole = pd.DataFrame({"entity_type": ["team"], "competition": ["liga"], "entity_id": ["10"]})
        kept, report = build_cohort(rows, {"1": "M", "2": "M", "4": "D"}, whole, 450)
        status = report.set_index("player_id").status
        self.assertEqual(list(kept.player_id), ["1"])
        self.assertEqual(status["2"], "under_min_minutes")
        self.assertEqual(status["3"], "unknown_position")
        self.assertEqual(status["4"], "club_without_team_profile")


class TeamProfileTests(unittest.TestCase):
    def test_matches_from_goalkeeper_starts_and_league_sum(self):
        rows = pd.DataFrame([
            _row(1, 10, 900, 10, totalPasses=300, saves=20), _row(2, 10, 900, 10, totalPasses=500),
            _row(3, 20, 450, 5, totalPasses=100, saves=10), _row(4, 20, 450, 5, totalPasses=200),
        ])
        whole, positional = build_profiles(rows, {"1": "G", "2": "M", "3": "G", "4": "M"}, 2026, {"liga": "Liga"})
        teams = whole[whole.entity_type.eq("team")].set_index("entity_id")
        self.assertEqual(teams.loc["10", "matches_played"], 10)
        self.assertEqual(teams.loc["10", "match_count_verification"], "goalkeeper_starts")
        self.assertAlmostEqual(teams.loc["10", "passes_per_match"], 80.0)
        league = whole[whole.entity_type.eq("league")].iloc[0]
        self.assertEqual(league.matches_played, 15)
        self.assertEqual(set(positional.position), {"G", "M"})
        styles = team_styles(whole)
        self.assertEqual(set(styles.columns) >= {"team_style_possession", "team_matches_played"}, True)

    def test_excluded_club_is_skipped(self):
        rows = pd.DataFrame([_row(1, 10, 900, 10), _row(2, 20, 900, 10)])
        whole, _ = build_profiles(rows, {"1": "G", "2": "G"}, 2026, {}, {"liga": {"T20"}})
        self.assertEqual(list(whole[whole.entity_type.eq("team")].entity_id), ["10"])


class VectorTests(unittest.TestCase):
    def test_centring_removes_position_means(self):
        rng = np.random.default_rng(0)
        players = pd.DataFrame({"player_position": ["M", "M", "M", "D", "D"], "competition": ["a", "a", "b", "a", "b"],
                                "team_id": ["1", "2", "3", "1", "3"]})
        p = rng.normal(size=(5, 16)) + 3
        teams = pd.DataFrame({"competition": ["a", "a", "b", "a", "b"], "entity_id": ["1", "2", "3", "1", "3"],
                              "position": ["M", "M", "M", "D", "D"]})
        t = rng.normal(size=(5, 16)) + 3
        leagues = pd.DataFrame({"competition": ["a", "b", "a", "b"], "position": ["M", "M", "D", "D"]})
        l_ = rng.normal(size=(4, 16)) + 3
        pc, tc, lc = centre(players, p, teams, t, leagues, l_)
        for block in (pc, tc, lc):
            np.testing.assert_allclose(np.linalg.norm(block, axis=1), 1, atol=1e-9)
        expected = (p[:3] - p[:3].mean(axis=0))
        np.testing.assert_allclose(pc[:3], expected / np.linalg.norm(expected, axis=1, keepdims=True))

    def test_zero_shot_fix(self):
        profiles = pd.DataFrame({"player_position": ["F", "F", "F"], "totalShots": [0, 5, 4], "minutesPlayed": [900] * 3,
                                 "raw_expected_goals_per90": [np.nan, 0.5, 0.3],
                                 "raw_goals_minus_xg_per90": [np.nan, 0.1, -0.1],
                                 "trait_level_expected_goals_per90": [np.nan, 60, 40],
                                 "trait_level_goals_minus_xg_per90": [np.nan, 55, 45]})
        fixed = fix_zero_shot_players(profiles)
        self.assertEqual(fixed.loc[0, "raw_expected_goals_per90"], 0.0)
        self.assertFalse(fixed["trait_level_expected_goals_per90"].isna().any())


if __name__ == "__main__":
    unittest.main()
