"""AE v3: trait groups, group-balanced reconstruction, VICReg penalties, v3 training runs."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from statistics_module.auto_encoder.features import (
    GK_TRAIT_GROUPS, GK_TRAITS, TRAIT_GROUPS, TRAITS, trait_group_indices,
)
from statistics_module.auto_encoder.model import reconstruction_loss
from statistics_module.auto_encoder.train import run_experiment
from statistics_module.auto_encoder.v3_loss import (
    covariance_penalty, group_balanced_block, group_balanced_reconstruction, variance_penalty,
)
from statistics_module.team_embedding.experiments import club_splits, train_one
from statistics_module.team_embedding.features import FEATURES, TEAM_FEATURE_GROUPS, team_group_indices
from test_auto_encoder import goalkeeper_profiles, sample_profiles
from test_team_experiments import profile


class GroupTests(unittest.TestCase):
    def test_groups_cover_every_trait_once(self):
        for groups, traits in ((TRAIT_GROUPS, TRAITS), (GK_TRAIT_GROUPS, GK_TRAITS),
                               (TEAM_FEATURE_GROUPS, FEATURES)):
            members = [name for group in groups.values() for name in group]
            self.assertEqual(len(members), len(set(members)))
            self.assertEqual(sorted(members), sorted(traits))
        self.assertEqual(sum(map(len, trait_group_indices("ae3"))), 70)
        self.assertEqual(sum(map(len, trait_group_indices("ae3b"))), 29)
        self.assertEqual(sum(map(len, team_group_indices())), 123)


class LossTests(unittest.TestCase):
    def test_group_balanced_matches_hand_calculation_and_ignores_masks(self):
        errors = torch.tensor([[1.0, 3.0, 10.0], [1.0, 5.0, 99.0]])
        observed = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]])
        # group A = column 0 (mean 1), group B = columns 1-2 observed cells 3, 10, 5 (mean 6)
        value = group_balanced_block(errors, observed, [[0], [1, 2]])
        self.assertAlmostEqual(float(value), (1 + 6) / 2, places=6)

    def test_fully_masked_group_is_left_out(self):
        errors = torch.tensor([[2.0, 7.0]])
        observed = torch.tensor([[1.0, 0.0]])
        self.assertAlmostEqual(float(group_balanced_block(errors, observed, [[0], [1]])), 2.0)

    def test_one_group_equals_plain_masked_mse(self):
        torch.manual_seed(0)
        prediction, target = torch.randn(5, 6), torch.randn(5, 6)
        observed = (torch.rand(5, 6) > 0.2).float()
        plain = reconstruction_loss(prediction, target, observed, raw_count=3)
        balanced = group_balanced_reconstruction(prediction, target, observed, [[0, 1, 2]], raw_count=3)
        self.assertAlmostEqual(float(plain), float(balanced), places=6)

    def test_variance_penalty(self):
        torch.manual_seed(0)
        self.assertAlmostEqual(float(variance_penalty(torch.randn(500, 4) * 3)), 0.0, places=6)
        collapsed = torch.ones(50, 4)
        self.assertAlmostEqual(float(variance_penalty(collapsed)), 1 - np.sqrt(1e-4), places=5)

    def test_covariance_penalty(self):
        decorrelated = torch.tensor([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])
        self.assertAlmostEqual(float(covariance_penalty(decorrelated)), 0.0, places=6)
        column = torch.randn(100, 1)
        duplicated = torch.cat([column, column], dim=1)
        self.assertGreater(float(covariance_penalty(duplicated)), 0.1)


class TrainingTests(unittest.TestCase):
    def test_v2_training_is_unchanged_without_v3(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "profiles.csv"
            sample_profiles().to_csv(source, index=False)
            first = run_experiment(source, "ae3", epochs=2, output_directory=root, name="a")
            second = run_experiment(source, "ae3", epochs=2, output_directory=root, name="b")
            self.assertEqual(first["test_loss"], second["test_loss"])
            self.assertNotIn("v3", json.loads(Path(first["settings"]).read_text()))

    def test_v3_player_runs_export_unit_vectors_and_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "profiles.csv"
            goalkeeper_profiles().to_csv(source, index=False)
            for experiment, extra in (("ae3", {}), ("ae1", {}), ("ae3b", {}), ("ae2", {"league_one_hot": True})):
                result = run_experiment(source, experiment, epochs=2, output_directory=root,
                                        name=f"v3_{experiment}", v3={"alpha": 0.1, "beta": 0.01}, **extra)
                settings = json.loads(Path(result["settings"]).read_text())
                self.assertEqual((settings["v3"]["alpha"], settings["v3"]["beta"]), (0.1, 0.01))
                for part in ("train", "validation", "test"):
                    self.assertIn("variance_penalty", settings["v3"][part])
                self.assertAlmostEqual(settings["v3"]["test"]["plain_reconstruction"], settings["test_loss"], places=6)
                embeddings = pd.read_csv(result["embeddings"])
                vectors = embeddings[[c for c in embeddings if c.startswith("embedding_")]].to_numpy()
                np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)

    def test_negative_penalty_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "profiles.csv"
            sample_profiles().to_csv(source, index=False)
            with self.assertRaises(ValueError):
                run_experiment(source, "ae3", epochs=1, output_directory=Path(directory), v3={"alpha": -1, "beta": 0})

    def test_v3_team_run_writes_to_output_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "v3"
            rows = [profile("premier_league", i, passes=i + 10) for i in range(12)]
            rows.append(profile("premier_league", "premier_league", passes=15, entity_type="league"))
            pd.DataFrame(rows).to_csv(root / "team_league_embedding_data.csv", index=False)
            settings = train_one(root, "t2", club_splits(pd.DataFrame(rows)), epochs=2,
                                 v3={"alpha": 0.1, "beta": 0.01}, output_root=out)
            self.assertTrue((out / "t2_team_league_embeddings.csv").exists())
            self.assertFalse((root / "t2_team_league_embeddings.csv").exists())
            self.assertEqual(settings["v3"]["alpha"], 0.1)
            self.assertIn("plain_reconstruction", settings["v3"]["test"])


if __name__ == "__main__":
    unittest.main()
