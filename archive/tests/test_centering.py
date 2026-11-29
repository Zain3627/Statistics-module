"""Centring of player/team/league embeddings before cosine search."""

import unittest

import numpy as np
import pandas as pd

from statistics_module.team_embedding.search import center_component_embeddings, context_similar_players
from statistics_module.team_embedding.weight_optimization import load_positions


def unit(vector):
    vector = np.asarray(vector, dtype=float)
    return vector / np.linalg.norm(vector)


def rows():
    """All vectors in a narrow cone around (1, 0, 0), as in the real embeddings.

    Club 0 has six players and clubs 1-2 one each, so a per-row team mean would differ
    from the per-team mean. League A has seven players, league B one.
    """
    rng = np.random.default_rng(0)
    teams = [0, 0, 0, 0, 0, 0, 1, 2]
    team_vectors = {0: unit([1, 0.2, 0.0]), 1: unit([1, -0.1, 0.1]), 2: unit([1, 0.0, -0.2])}
    league_vectors = {"a": unit([1, 0.05, 0.0]), "b": unit([1, -0.05, 0.02])}
    data = []
    for i, team in enumerate(teams):
        league = "b" if team == 2 else "a"
        row = dict(player_id=i, player_name=f"P{i}", player_position="M", team_id=team, team_name=f"C{team}",
                   competition=league, split="train" if i % 4 else "test",
                   player_weight=1 / 3, team_weight=1 / 3, league_weight=1 / 3)
        vectors = {"player": unit([1, *rng.normal(0, 0.2, 2)]), "team": team_vectors[team],
                   "league": league_vectors[league]}
        for name, vector in vectors.items():
            for d, value in enumerate(vector):
                row[f"{name}_embedding_{d:02d}"] = value
        data.append(row)
    return pd.DataFrame(data), team_vectors, league_vectors


def columns(name):
    return [f"{name}_embedding_{d:02d}" for d in range(3)]


class CenteringTests(unittest.TestCase):
    def test_rows_are_unit_vectors_and_player_mean_is_removed(self):
        data, _, _ = rows()
        centred, _ = center_component_embeddings(data)
        for name in ("player", "team", "league"):
            np.testing.assert_allclose(np.linalg.norm(centred[columns(name)].to_numpy(), axis=1), 1, atol=1e-9)
        raw = data[columns("player")].to_numpy()
        expected = (raw - raw.mean(axis=0)) / np.linalg.norm(raw - raw.mean(axis=0), axis=1, keepdims=True)
        np.testing.assert_allclose(centred[columns("player")].to_numpy(), expected, atol=1e-9)

    def test_teams_and_leagues_count_once(self):
        data, team_vectors, league_vectors = rows()
        _, settings = center_component_embeddings(data)
        block = settings["positions"]["M"]
        self.assertEqual(block["team"]["entities"], 3)
        self.assertEqual(block["league"]["entities"], 2)
        self.assertEqual(block["player"]["entities"], 8)
        np.testing.assert_allclose(block["team"]["mean"], np.mean(list(team_vectors.values()), axis=0), atol=1e-9)
        np.testing.assert_allclose(block["league"]["mean"], np.mean(list(league_vectors.values()), axis=0), atol=1e-9)

    def test_centring_spreads_scores(self):
        data, _, _ = rows()
        centred, _ = center_component_embeddings(data)
        raw = data[columns("player")].to_numpy()
        new = centred[columns("player")].to_numpy()
        upper = np.triu_indices(len(raw), 1)
        self.assertGreater((raw @ raw.T)[upper].mean(), 0.8)
        self.assertLess(abs((new @ new.T)[upper].mean()), 0.3)

    def test_positions_are_centred_separately(self):
        data, _, _ = rows()
        other = data.copy()
        other["player_id"] += 100
        other["player_position"] = "D"
        for name in ("player", "team", "league"):
            other[columns(name)] = -other[columns(name)].to_numpy()
        _, settings = center_component_embeddings(pd.concat([data, other], ignore_index=True))
        np.testing.assert_allclose(settings["positions"]["D"]["team"]["mean"],
                                   -np.asarray(settings["positions"]["M"]["team"]["mean"]), atol=1e-9)

    def test_inconsistent_team_vectors_are_rejected(self):
        data, _, _ = rows()
        data.loc[0, columns("team")] = unit([0, 1, 0])
        with self.assertRaises(ValueError):
            center_component_embeddings(data)

    def test_input_is_not_modified_and_search_accepts_output(self):
        data, _, _ = rows()
        before = data.copy()
        centred, _ = center_component_embeddings(data)
        pd.testing.assert_frame_equal(data, before)
        result = context_similar_players(centred, 0, limit=3, exclude_own_club=False)
        self.assertEqual(len(result), 3)
        self.assertTrue(result.similarity_score.between(-1, 1).all())
        self.assertIn("M", load_positions(centred))


if __name__ == "__main__":
    unittest.main()
