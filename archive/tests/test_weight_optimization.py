"""NSGA-II weight optimisation: redundancy, dominance, crowding, final pick, search filter."""

import unittest

import numpy as np
import pandas as pd

from statistics_module.team_embedding.search import context_similar_players
from statistics_module.team_embedding.weight_optimization import (
    WEIGHT_COLUMNS, CombinedData, closest_to_ideal, crowding_distance, dominates, load_positions, normalise_weights,
    non_dominated_sort, nsga2, pareto_filter, redundancy, simplex_grid,
)


def unit(vector):
    vector = np.asarray(vector, dtype=float)
    return vector / np.linalg.norm(vector)


def context_rows(n=12, clubs=4):
    """Players on a circle so that player similarity falls with distance; 2 leagues."""
    rows = []
    for i in range(n):
        angle = i * 0.2
        row = dict(player_id=i, player_name=f"P{i}", player_position="F", team_id=i % clubs,
                   team_name=f"Club {i % clubs}", competition="league_a" if i % clubs < 2 else "league_b",
                   split="train" if i % 3 else "test", player_weight=1 / 3, team_weight=1 / 3, league_weight=1 / 3)
        for name, vector in (("player", [np.cos(angle), np.sin(angle)]),
                             ("team", [1, 0.3 * (i % clubs)]),
                             ("league", [1, 0.1 if i % clubs < 2 else -0.1])):
            for d, value in enumerate(unit(vector)):
                row[f"{name}_embedding_{d:02d}"] = value
        rows.append(row)
    return pd.DataFrame(rows)


class RedundancyTests(unittest.TestCase):
    def test_ronaldo_style_list(self):
        clubs = [["Qadsiah", "Qadsiah", "Qadsiah", "Barca", "Barca", "Fener", "Ahli", "Hilal", "Lens", "Lorient"]]
        leagues = [["sa"] * 5 + ["es", "es", "fr", "fr", "tr"]]
        codes = lambda rows: np.array([pd.factorize(pd.Series(rows[0]))[0]])
        self.assertAlmostEqual(redundancy(codes(clubs))[0], 0.3)
        self.assertAlmostEqual(redundancy(codes(leagues))[0], 0.6)
        self.assertAlmostEqual(redundancy(np.arange(10)[None, :])[0], 0.0)


class DominanceTests(unittest.TestCase):
    # phone example: (camera, battery), both maximised
    phones = np.array([[9, 5], [7, 7], [5, 9], [6, 6]], dtype=float)

    def test_dominance_and_groups(self):
        self.assertTrue(dominates(self.phones[1], self.phones[3]))
        self.assertFalse(dominates(self.phones[0], self.phones[2]))
        self.assertEqual(non_dominated_sort(self.phones), [[0, 1, 2], [3]])

    def test_crowding_ends_are_infinite(self):
        distance = crowding_distance(self.phones[:3])
        self.assertTrue(np.isinf(distance[0]) and np.isinf(distance[2]))
        self.assertAlmostEqual(distance[1], 2.0)


class FinalPickTests(unittest.TestCase):
    def test_shared_keeps_small_league_gap_small(self):
        goals = ("cos_player", "cos_team", "cos_league")
        best = np.array([0.958, 0.986, 1.000])
        front = pd.DataFrame({
            "w_player": [0.10, 0.35, 1.0, 0.0], "w_team": [0.30, 0.45, 0.0, 1.0], "w_league": [0.60, 0.20, 0.0, 0.0],
        })
        misses = np.array([[0.023, 0.007, 0.002], [0.006, 0.011, 0.006],   # A and B from the explanation
                           [0.0, 0.032, 0.009], [0.111, 0.0, 0.0]])        # extremes that set the spreads
        front[list(goals)] = best - misses
        stretched, _ = closest_to_ideal(front, goals, "stretched")
        shared, _ = closest_to_ideal(front, goals, "shared")
        self.assertEqual(stretched, 0)   # A: the tiny league miss of B is blown up
        self.assertEqual(shared, 1)      # B: misses little on every goal

    def test_redundancy_goals_are_minimised(self):
        goals = ("cos_player", "club_red")
        front = pd.DataFrame({"w_player": [1, .5, 0], "w_team": [0, .5, 1], "w_league": [0, 0, 0],
                              "cos_player": [0.9, 0.85, 0.5], "club_red": [0.5, 0.1, 0.0]})
        index, _ = closest_to_ideal(front, goals, "shared")
        self.assertEqual(index, 1)


class WeightTests(unittest.TestCase):
    def test_normalise(self):
        np.testing.assert_allclose(normalise_weights([2, 1, 1]), [0.5, 0.25, 0.25])
        np.testing.assert_allclose(normalise_weights([-1, 0, 0]), [1 / 3] * 3)
        grid = simplex_grid(0.25)
        self.assertEqual(len(grid), 15)
        np.testing.assert_allclose(grid.sum(axis=1), 1)


class SearchAndOptimiserTests(unittest.TestCase):
    def test_own_club_is_excluded_and_position_weights_used(self):
        data = context_rows()
        result = context_similar_players(data, 0, limit=5)
        self.assertFalse(result.team_id.eq(0).any())
        kept = context_similar_players(data, 0, limit=11, exclude_own_club=False)
        self.assertTrue(kept.team_id.eq(0).any())
        mixed = data.copy()
        mixed.loc[0, "player_weight"] = 0.9
        with self.assertRaisesRegex(ValueError, "same weights"):
            context_similar_players(mixed, 0)

    def test_evaluate_and_nsga2_match_grid_front(self):
        positions = load_positions(context_rows())
        data = positions["F"]
        goals = ("cos_player", "cos_team", "cos_league")
        values = data.evaluate((1, 0, 0), ("train",), limit=3)
        self.assertEqual(set(values), {"cos_player", "cos_team", "cos_league", "club_red", "league_red"})
        objective = lambda w: data.evaluate(w, ("train",), limit=3)
        front = nsga2(objective, goals, population=12, generations=8, seed=0)
        self.assertTrue(np.allclose(front[WEIGHT_COLUMNS].sum(axis=1), 1))
        grid = simplex_grid(0.1)
        raw = np.array([[objective(w)[g] for g in goals] for w in grid])
        grid_frame = pd.DataFrame(grid, columns=WEIGHT_COLUMNS).assign(**{g: raw[:, i] for i, g in enumerate(goals)})
        grid_front = pareto_filter(grid_frame, goals)
        best_grid = grid_front[list(goals)].max().to_numpy()
        best_ga = front[list(goals)].max().to_numpy()
        np.testing.assert_allclose(best_ga, best_grid, atol=1e-9)   # NSGA-II reaches every goal's best value

    def test_single_weight_set_averages_over_all_players(self):
        data = pd.concat([context_rows(), context_rows().assign(
            player_id=lambda d: d.player_id + 100, player_position="D")], ignore_index=True)
        positions = load_positions(data)
        combined = CombinedData(positions)
        weights = (0.5, 0.3, 0.2)
        parts = [p.evaluate(weights, ("train",), 3) for p in positions.values()]
        counts = [len(p.queries(("train",))) for p in positions.values()]
        expected = np.average([r["cos_team"] for r in parts], weights=counts)
        self.assertAlmostEqual(combined.evaluate(weights, ("train",), 3)["cos_team"], expected)
        self.assertEqual(len(combined.queries(("train",))), sum(counts))


if __name__ == "__main__":
    unittest.main()


class DefenderFootFilterTests(unittest.TestCase):
    def data(self, position="D"):
        data = context_rows(n=12, clubs=12)
        data["player_position"] = position
        feet = ["Left", "Left", "Right", "Both", None, "Left", "Right", "Right", "Both", None, "Left", "Right"]
        data["player_preferred_foot"] = feet
        return data

    def test_off_by_default(self):
        result = context_similar_players(self.data(), 0, limit=11)
        self.assertEqual(len(result), 11)
        self.assertEqual(result.attrs["foot_filter"], "off")

    def test_left_footed_defender_gets_left_or_both(self):
        result = context_similar_players(self.data(), 0, limit=11, same_foot_for_defenders=True)
        self.assertEqual(set(result.player_preferred_foot), {"Left", "Both"})
        self.assertEqual(sorted(result.player_id), [1, 3, 5, 8, 10])
        self.assertEqual(result.attrs["foot_filter"], "applied: Left")

    def test_both_footed_defender_gets_every_known_foot(self):
        result = context_similar_players(self.data(), 3, limit=11, same_foot_for_defenders=True)
        self.assertEqual(len(result), 9)  # 11 others minus 2 unknown
        self.assertFalse(result.player_preferred_foot.isna().any())

    def test_unknown_query_foot_applies_no_filter(self):
        result = context_similar_players(self.data(), 4, limit=11, same_foot_for_defenders=True)
        self.assertEqual(len(result), 11)
        self.assertTrue(result.attrs["foot_filter"].startswith("not applied"))

    def test_other_positions_are_not_filtered(self):
        result = context_similar_players(self.data("M"), 0, limit=11, same_foot_for_defenders=True)
        self.assertEqual(len(result), 11)
        self.assertEqual(result.attrs["foot_filter"], "off")

    def test_missing_column_is_an_error_for_defenders(self):
        with self.assertRaises(ValueError):
            context_similar_players(self.data().drop(columns="player_preferred_foot"), 0,
                                    same_foot_for_defenders=True)
