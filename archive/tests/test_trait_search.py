"""Checks for the v2 coach trait search (statistics_module.trait_search)."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from statistics_module.trait_search import Filters, Rule, TraitSearch
from statistics_module.trait_search.data import (
    SearchData, add_extra_risk_columns, add_team_styles, fix_zero_shot_players, join_cohort_and_profiles, physical_unavailable_leagues,
    pooled_level,
)
from statistics_module.trait_search.engine import validate_rules

DATA = Path(__file__).resolve().parents[1] / "data/processed/2025"
REAL = all((DATA / name).is_file() for name in (
    "final_trial_player_embeddings.csv", "player_trait_profiles.csv", "team_league_embedding_data.csv"))
TRAITS = ("key_passes_per90", "pass_accuracy", "possession_losses_per100_touches", "headed_goals_per90",
          "cross_accuracy", "distance_covered_per90", "passes_per90", "assists_per90", "expected_assists_per90")


def synthetic_players(n: int = 40) -> pd.DataFrame:
    """Defenders in two leagues; league B is weaker on passing and has no physical data."""
    rng = np.random.default_rng(7)
    league = np.where(np.arange(n) < n // 2, "league_a", "league_b")
    frame = pd.DataFrame({
        "player_id": np.arange(1, n + 1), "player_name": [f"P{i}" for i in range(1, n + 1)],
        "team_id": [str(100 + i % 4) for i in range(n)], "team_name": [f"T{i % 4}" for i in range(n)],
        "competition": league, "player_position": "D", "minutesPlayed": np.linspace(600, 3000, n).round(),
        "player_date_of_birth": ["2000-01-01T00:00:00+00:00"] * n, "player_market_value": 1e6,
        "player_preferred_foot": ["Right", "Left", "Both", "Right"] * (n // 4), "player_height_cm": 185.0,
        "team_goal_diff_pct": [90.0, 50.0, 50.0, 10.0] * (n // 4),
    })
    frame.loc[0:3, ["player_date_of_birth", "player_market_value", "player_preferred_foot", "player_height_cm"]] = np.nan
    frame["raw_key_passes_per90"] = np.linspace(0.1, 2.0, n)
    frame["raw_pass_accuracy"] = np.where(league == "league_a", 0.85, 0.70) + rng.normal(0, 0.02, n)
    frame["totalPasses"] = 800
    frame["raw_possession_losses_per100_touches"] = np.linspace(30, 10, n)
    frame["touches"] = 1000
    headers = np.zeros(n)
    headers[[5, 6, 7]] = [0.05, 0.10, 0.20]
    frame["raw_headed_goals_per90"] = headers
    frame["totalCross"] = np.where(np.arange(n) % 10 == 0, 0, np.where(np.arange(n) % 10 == 1, 3, 30))
    frame["raw_cross_accuracy"] = np.where(frame.totalCross.eq(0), np.nan, np.linspace(0.1, 0.4, n))
    frame["raw_distance_covered_per90"] = np.where(league == "league_a", np.linspace(9, 11, n), np.nan)
    frame["raw_passes_per90"] = np.linspace(20, 60, n)
    frame["raw_assists_per90"] = 0.1
    frame["raw_expected_assists_per90"] = 0.1
    frame.loc[39, "raw_assists_per90"] = 0.2
    frame.loc[39, "raw_expected_assists_per90"] = 0.01
    for key in TRAITS:
        frame[f"trait_level_{key}"] = pooled_level(frame, key)
    return frame


def engine(frame: pd.DataFrame | None = None) -> TraitSearch:
    frame = synthetic_players() if frame is None else frame
    return TraitSearch(SearchData(frame, physical_unavailable=physical_unavailable_leagues(frame)))


def ranks(result) -> list[int]:
    return result.table.player_id.tolist()


class RuleValidationTests(unittest.TestCase):
    def test_weights_must_be_whole_numbers_from_one_to_five(self):
        for weight in (0, 6, 2.5, True):
            with self.assertRaises(ValueError):
                validate_rules("D", [Rule("key_passes_per90", weight)])
        self.assertEqual(validate_rules("D", [Rule("key_passes_per90", 5)])[0][1], "higher")

    def test_style_traits_need_an_end_and_fixed_traits_keep_their_direction(self):
        with self.assertRaises(ValueError):
            validate_rules("D", [Rule("passes_per90", 2)])
        with self.assertRaises(ValueError):
            validate_rules("D", [Rule("possession_losses_per100_touches", 1, "high")])
        self.assertEqual(validate_rules("D", [Rule("passes_per90", 2, "low")])[0][1], "lower")

    def test_removed_and_wrong_position_traits_are_rejected(self):
        for rule in (Rule("clearance_reliance"), Rule("top_speed"), Rule("save_percentage")):
            with self.assertRaises(ValueError):
                validate_rules("D", [rule])


class ScoringTests(unittest.TestCase):
    def test_lower_is_better_sorts_smallest_first(self):
        result = engine().search("D", [Rule("possession_losses_per100_touches")], limit=None)
        self.assertEqual(ranks(result)[0], 40)

    def test_style_end_reverses_the_order(self):
        high = engine().search("D", [Rule("passes_per90", 1, "high")], limit=None)
        low = engine().search("D", [Rule("passes_per90", 1, "low")], limit=None)
        self.assertEqual(ranks(high), ranks(low)[::-1])

    def test_score_is_the_weighted_average_and_breakdown_adds_up(self):
        result = engine().search("D", [Rule("key_passes_per90", 3), Rule("possession_losses_per100_touches", 1)],
                                 limit=None)
        for record in result.players:
            items = {item["trait"]: item for item in record["breakdown"]}
            expected = (3 * items["key_passes_per90"]["score"] + items["possession_losses_per100_touches"]["score"]) / 4
            self.assertAlmostEqual(record["score"], expected, delta=0.11)
            self.assertAlmostEqual(sum(item["points"] for item in record["breakdown"]), record["score"], delta=0.2)
        self.assertEqual([r["share"] for r in result.rules], [75.0, 25.0])

    def test_flat_trait_is_scored_by_rank_of_the_actual_count(self):
        frame = synthetic_players()
        self.assertEqual(frame.trait_level_headed_goals_per90.nunique(), 1)
        result = engine(frame).search("D", [Rule("headed_goals_per90")], limit=3)
        self.assertEqual(ranks(result), [8, 7, 6])
        self.assertTrue(any("Rare event" in note for note in result.notes))

    def test_ties_break_on_the_raw_value(self):
        frame = synthetic_players()
        frame["trait_level_key_passes_per90"] = 60.0
        frame.loc[frame.player_id.eq(2), "trait_level_key_passes_per90"] = 60.0
        frame["raw_key_passes_per90"] = frame["raw_key_passes_per90"].astype(float)
        result = engine(frame).search("D", [Rule("key_passes_per90")], limit=2)
        self.assertEqual(ranks(result), [40, 39])

    def test_own_league_view_rates_players_against_their_league(self):
        search = engine()
        all_view = search.search("D", [Rule("pass_accuracy")], limit=None)
        own_view = search.search("D", [Rule("pass_accuracy")], view="own", limit=None)
        best_b = own_view.table[own_view.table.competition.eq("league_b")].iloc[0]
        all_rank = all_view.table.set_index("player_id").loc[best_b.player_id, "rank"]
        self.assertGreater(all_rank, 15)
        self.assertLessEqual(best_b["rank"], 2)
        record = next(r for r in own_view.players if r["player_id"] == best_b.player_id)
        self.assertGreaterEqual(record["breakdown"][0]["pct_league"], 90)


class ExclusionAndFilterTests(unittest.TestCase):
    def test_missing_selected_trait_excludes_the_player_with_a_reason(self):
        result = engine().search("D", [Rule("cross_accuracy"), Rule("distance_covered_per90", 1, "high")],
                                 limit=None)
        self.assertEqual(result.removed["Cross accuracy: no crosses"], 4)  # each player counted once
        self.assertEqual(result.removed["Distance covered per 90: physical data unavailable in league_b"], 18)
        self.assertEqual(len(result.table), 18)

    def test_metadata_filters_drop_unknown_players_only_when_used(self):
        search = engine()
        unfiltered = search.search("D", [Rule("key_passes_per90")], limit=None)
        self.assertEqual(len(unfiltered.table), 40)
        filtered = search.search("D", [Rule("key_passes_per90")], filters=Filters(max_age=40), limit=None)
        self.assertEqual(filtered.removed["filter: personal information unknown"], 4)
        self.assertEqual(len(filtered.table), 36)

    def test_both_footed_players_match_left_or_right(self):
        result = engine().search("D", [Rule("key_passes_per90")], filters=Filters(foot="Left"), limit=None)
        self.assertEqual(set(engine().data.players.set_index("player_id").loc[result.table.player_id,
                                                                              "player_preferred_foot"]),
                         {"Left", "Both"})

    def test_filters_never_change_scores_or_percentiles(self):
        search = engine()
        full = {r["player_id"]: r for r in search.search("D", [Rule("key_passes_per90")], limit=None).players}
        some = search.search("D", [Rule("key_passes_per90")], filters=Filters(leagues=["league_a"]), limit=None)
        for record in some.players:
            self.assertEqual(record["score"], full[record["player_id"]]["score"])
            self.assertEqual(record["breakdown"][0]["pct_all"], full[record["player_id"]]["breakdown"][0]["pct_all"])


def record_of(result, player_id: int) -> dict:
    return next(r for r in result.players if r["player_id"] == player_id)


class StrengthAndWeakPointTests(unittest.TestCase):
    def test_elite_strong_and_below_average(self):
        result = engine().search("D", [Rule("key_passes_per90")], limit=None)
        pct = {r["player_id"]: r["breakdown"][0]["pct_all"] for r in result.players}
        elite = next(i for i, v in pct.items() if v >= 90)
        strong = next(i for i, v in pct.items() if 75 <= v < 90)
        weak = next(i for i, v in pct.items() if v < 50)
        middle = next(i for i, v in pct.items() if 50 <= v < 75)
        self.assertTrue(record_of(result, elite)["strengths"][0].startswith("Elite – Key passes"))
        self.assertTrue(record_of(result, strong)["strengths"][0].startswith("Strong – Key passes"))
        self.assertTrue(record_of(result, weak)["weak_points"][0].startswith("Below average – Key passes"))
        self.assertFalse(any("Key passes" in line for line in record_of(result, middle)["strengths"]
                             + record_of(result, middle)["weak_points"]))

    def test_weakest_chosen_trait_when_far_below_the_best(self):
        frame = synthetic_players()
        frame.loc[frame.player_id.eq(40), "raw_passes_per90"] = 44.0  # about the 60th percentile
        frame["trait_level_passes_per90"] = pooled_level(frame, "passes_per90")
        result = engine(frame).search("D", [Rule("key_passes_per90"), Rule("passes_per90", 1, "high")], limit=None)
        record = record_of(result, 40)
        self.assertTrue(record["strengths"][0].startswith("Elite – Key passes"))
        self.assertTrue(any(line.startswith("Weakest of your chosen traits – Passes per 90")
                            for line in record["weak_points"]))
        self.assertFalse(any("Below average" in line for line in record["weak_points"]))

    def test_unchosen_standout_traits_are_marked(self):
        result = engine().search("D", [Rule("passes_per90", 1, "high")], limit=None)
        top = record_of(result, 40)
        self.assertTrue(any(line.startswith("Elite (not in your search) – Key passes") for line in top["strengths"]))
        bottom = record_of(result, 1)
        self.assertTrue(any(line.startswith("Very weak (not in your search) – Key passes")
                            for line in bottom["weak_points"]))
        for record in result.players:  # hidden-risk traits never appear here; shared zeros are never "very weak"
            lines = record["strengths"] + record["weak_points"]
            self.assertFalse(any("Possession losses" in line for line in lines))
            self.assertFalse(any("Very weak" in line and "Headed goals" in line for line in record["weak_points"]))
        self.assertTrue(any("Headed goals" in line for line in record_of(result, 8)["strengths"]))


class RiskAndWarningTests(unittest.TestCase):
    def test_hidden_risk_flags_the_worst_unselected_trait_without_a_cap(self):
        frame = synthetic_players()
        for key in ("yellow_cards_per90", "dribbled_past_per90", "dispossessed_per90", "possession_losses_per90"):
            frame[f"raw_{key}"] = np.linspace(0.05, 0.5, 40)
            frame[f"trait_level_{key}"] = pooled_level(frame, key)
        result = engine(frame).search("D", [Rule("key_passes_per90")], limit=None)
        self.assertEqual(len(record_of(result, 40)["hidden_risks"]), 4)  # more than the old cap of 3
        self.assertFalse(any("Yellow cards" in risk for risk in record_of(result, 1)["hidden_risks"]))

    def test_extra_risks_and_availability_warnings(self):
        frame = synthetic_players()
        frame["extra_errors_to_goal_per90"] = 0.0
        frame.loc[frame.player_id.eq(10), "extra_errors_to_goal_per90"] = 0.2
        frame["extra_start_share"] = 1.0
        frame.loc[frame.player_id.eq(11), "extra_start_share"] = 0.2
        frame["matchesStarted"], frame["appearances"] = 20, 20
        frame.loc[frame.player_id.eq(11), "matchesStarted"] = 4
        result = engine(frame).search("D", [Rule("key_passes_per90")], limit=None)
        self.assertTrue(any(r.startswith("Errors leading to a goal") for r in record_of(result, 10)["hidden_risks"]))
        self.assertTrue(any(w.startswith("Started only 4 of 20") for w in record_of(result, 11)["warnings"]))
        self.assertFalse(any("Started only" in w for w in record_of(result, 12)["warnings"]))

    def test_small_sample_warning_below_twenty_attempts(self):
        frame = synthetic_players()
        frame.loc[frame.player_id.eq(12), "totalCross"] = 19
        frame.loc[frame.player_id.eq(13), "totalCross"] = 20
        result = engine(frame).search("D", [Rule("cross_accuracy")], limit=None)
        self.assertTrue(any("based on only 19 crosses" in w for w in record_of(result, 12)["warnings"]))
        self.assertFalse(any("based on only" in w for w in record_of(result, 13)["warnings"]))
        self.assertTrue(any("minutes played" in w for w in record_of(result, 2)["warnings"]))

    def test_goals_and_assists_against_expected(self):
        frame = synthetic_players()
        minutes = frame.minutesPlayed
        frame["raw_goals_per90"], frame["raw_expected_goals_per90"] = 0.0, 0.0
        frame["raw_assists_per90"], frame["raw_expected_assists_per90"] = 0.0, 0.0
        cases = {20: ("raw_goals_per90", 3), 21: ("raw_expected_goals_per90", 3),
                 22: ("raw_expected_assists_per90", 3), 23: ("raw_assists_per90", 3), 24: ("raw_goals_per90", 2.9)}
        for player_id, (column, count) in cases.items():
            index = frame.index[frame.player_id.eq(player_id)][0]
            frame.loc[index, column] = count * 90 / minutes[index]
        result = engine(frame).search("D", [Rule("key_passes_per90")], limit=None)
        self.assertTrue(any("Scores more than his chances" in s for s in record_of(result, 20)["strengths"]))
        self.assertTrue(any("Scores fewer than his chances" in w for w in record_of(result, 21)["weak_points"]))
        self.assertTrue(any("teammates didn't finish" in s for s in record_of(result, 22)["strengths"]))
        self.assertTrue(any("Assists flattered" in w for w in record_of(result, 23)["warnings"]))
        self.assertFalse(any("chances suggest" in s for s in record_of(result, 24)["strengths"]))


class TeamStyleTests(unittest.TestCase):
    def setUp(self):
        frame = synthetic_players()
        frame["team_style_possession"] = [95.0, 50.0, 50.0, 5.0] * 10   # team T0 high, T3 low
        self.frame = frame

    def search(self, rho: float):
        data = SearchData(self.frame, physical_unavailable_leagues(self.frame),
                          links={"D": {"key_passes_per90": {"possession": rho}}})
        return TraitSearch(data).search("D", [Rule("key_passes_per90")], limit=None)

    def test_boosted_and_despite_notes(self):
        result = self.search(0.5)
        boosted, despite = record_of(result, 37), record_of(result, 40)  # team T0 (high) / T3 (low)
        self.assertTrue(boosted["team_notes"][0].startswith("Key passes per 90 may be boosted: T0 keeps the ball"))
        self.assertIn("achieved even though T3 has little of the ball", despite["team_notes"][0])
        self.assertEqual(despite["team_style"]["Possession"], 5)

    def test_no_note_for_weak_link_middle_team_or_low_percentile(self):
        self.assertTrue(all(not r["team_notes"] for r in self.search(0.2).players))
        result = self.search(0.5)
        self.assertEqual(record_of(result, 38)["team_notes"], [])  # middle team
        self.assertEqual(record_of(result, 1)["team_notes"], [])   # trait percentile below 75


class DataPreparationTests(unittest.TestCase):
    def test_join_requires_identical_players(self):
        cohort = pd.DataFrame({"player_id": [1, 2], "minutesPlayed": [900, 900], "embedding_00": [0.1, 0.2]})
        profiles = pd.DataFrame({"player_id": [1, 3], "raw_passes_per90": [10, 20]})
        with self.assertRaises(ValueError):
            join_cohort_and_profiles(cohort, profiles)
        joined = join_cohort_and_profiles(cohort, profiles.assign(player_id=[1, 2]))
        self.assertNotIn("embedding_00", joined)

    def test_zero_shot_players_get_zero_xg(self):
        frame = synthetic_players()
        frame["totalShots"] = 10
        frame.loc[0, "totalShots"] = 0
        frame["raw_expected_goals_per90"] = np.linspace(0.01, 0.3, 40)
        frame["raw_goals_minus_xg_per90"] = 0.0
        frame.loc[0, ["raw_expected_goals_per90", "raw_goals_minus_xg_per90"]] = np.nan
        fixed = fix_zero_shot_players(frame)
        self.assertEqual(fixed.loc[0, "raw_expected_goals_per90"], 0)
        self.assertTrue(fixed.trait_level_expected_goals_per90.notna().all())

    def test_physical_unavailable_below_half_coverage_and_team_styles(self):
        frame = synthetic_players()
        self.assertEqual(physical_unavailable_leagues(frame), {"league_b"})
        teams = pd.DataFrame({
            "entity_type": "team", "competition": "league_a", "entity_id": ["100", "101"], "matches_played": 30,
            "passes_per_match": [600.0, 300.0], "long_balls_per_match": [40.0, 60.0],
            "attacking_third_possession_wins_per_match": [5.0, 2.0], "shots_per_match": [18.0, 9.0],
            "goals_per_match": [2.0, 1.0], "gk_goals_conceded_per_match": [1.0, 2.0], "saves_per_match": [2.0, 4.0]})
        styled = add_team_styles(frame, teams)
        self.assertEqual(styled.loc[0, "team_style_possession"], 100.0)
        self.assertEqual(styled.loc[1, "team_style_direct"], 100.0)
        self.assertAlmostEqual(styled.loc[0, "extra_team_minutes_share"], 600 / 2700)
        self.assertTrue(styled.loc[styled.competition.eq("league_b"), "team_style_possession"].isna().all())

    def test_extra_risk_columns_from_prepared_counts(self):
        frame = synthetic_players()
        prepared = pd.DataFrame({"player_id": frame.player_id, "errorLeadToGoal": 1, "redCards": 0,
                                 "aerialLost": 9, "duelLost": 12})
        out = add_extra_risk_columns(frame.assign(matchesStarted=10, appearances=20), prepared)
        self.assertAlmostEqual(out.loc[0, "extra_errors_to_goal_per90"], 90 / out.loc[0, "minutesPlayed"])
        self.assertAlmostEqual(out.loc[0, "extra_ground_lost_per90"], 3 * 90 / out.loc[0, "minutesPlayed"])
        self.assertEqual(out.loc[0, "extra_start_share"], 0.5)


@unittest.skipUnless(REAL, "2025 processed files are not available")
class RealDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.search = TraitSearch.from_directory(DATA)

    def test_loads_whole_cohort(self):
        self.assertEqual(len(self.search.data.players), 3143)
        self.assertIn("egyptian_premier_league", self.search.data.physical_unavailable)

    def test_creative_midfielder_search(self):
        result = self.search.search("M", [Rule("key_passes_per90", 3), Rule("pass_accuracy", 2),
                                          Rule("possession_losses_per100_touches", 1)], limit=3)
        self.assertTrue({"Pedri", "Joshua Kimmich"} <= set(result.table.player_name))

    def test_headed_goals_weight_counts_for_defenders(self):
        table = self.search.search("D", [Rule("aerial_duel_win_rate", 3), Rule("headed_goals_per90", 5)],
                                   limit=None).table.set_index("player_name")["rank"]
        self.assertLess(table["Aitor Paredes"], table["Giorgio Scalvini"])
        self.assertLess(table["Giorgio Scalvini"], table["Alejandro Francés"])

    def test_new_insights_for_known_players(self):
        mids = {r["player_name"]: r for r in self.search.search(
            "M", [Rule("passes_per90", 3, "high"), Rule("key_passes_per90", 1)], limit=None).players}
        self.assertTrue(any(n.startswith("Passes per 90 may be boosted: FC Barcelona") for n in mids["Pedri"]["team_notes"]))
        self.assertTrue(any("achieved even though Sunderland" in n for n in mids["Granit Xhaka"]["team_notes"]))
        self.assertTrue(any("Assists flattered" in w for w in mids["Bruno Fernandes"]["warnings"]))
        forwards = {r["player_name"]: r for r in self.search.search("F", [Rule("expected_goals_per90")], limit=None).players}
        self.assertTrue(any("Scores more than his chances" in s for s in forwards["Harry Kane"]["strengths"]))
        defenders = {r["player_name"]: r for r in self.search.search("D", [Rule("key_passes_per90")], limit=None).players}
        self.assertTrue(any("teammates didn't finish" in s for s in defenders["David Raum"]["strengths"]))

    def test_distance_search_leaves_out_egypt(self):
        result = self.search.search("M", [Rule("distance_covered_per90", 1, "high")], limit=None)
        self.assertNotIn("egyptian_premier_league", set(result.table.competition))
        self.assertTrue(any("unavailable in egyptian_premier_league" in r for r in result.removed))


if __name__ == "__main__":
    unittest.main()
