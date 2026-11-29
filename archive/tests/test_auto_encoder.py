"""Preprocessing, model, retrieval, and export regression checks."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from statistics_module.auto_encoder.features import GK_MASKED, GK_TRAITS, PHYSICAL, TRAITS, feature_columns
from statistics_module.auto_encoder.global_traits import GlobalTraitLevels
from statistics_module.auto_encoder.leagues import DOMESTIC_LEAGUES, DomesticLeagueEncoder
from statistics_module.auto_encoder.model import PlayerAutoencoder, reconstruction_loss
from statistics_module.auto_encoder.position_preprocessing import PositionProfilePreprocessor
from statistics_module.auto_encoder.position_traits import PositionTraitLevels
from statistics_module.auto_encoder.preprocessing import (
    ProfilePreprocessor, assign_splits, prepare_profiles,
)
from statistics_module.auto_encoder.search import similar_players
from statistics_module.auto_encoder.train import run_experiment
from statistics_module.feature_pipeline.player_traits import _robust_scale, _shrink_to_cohort
from statistics_module.feature_pipeline.trait_catalogue import TRAIT_DEFINITIONS, TRAITS_BY_KEY


def sample_profiles():
    """Small synthetic cohort with enough rows to stratify all three positions."""
    rows = []
    for position in "DMF":
        for number in range(12):
            row = {"player_id": len(rows) + 1, "player_name": f"Player {len(rows) + 1}",
                   "player_position": position, "minutesPlayed": 900,
                   "season_year": 2025, "team_name": "Example FC",
                   "team_id": {"D": 1, "M": 2, "F": 3}[position],
                   "competition": {"D": "premier_league,uefa_champions_league",
                                   "M": "la_liga", "F": "uefa_champions_league"}[position]}
            for trait in TRAITS:
                row[f"raw_{trait}"] = (number + 1) / 10
                row[f"trait_level_{trait}"] = 40 + number
                row.setdefault(TRAITS_BY_KEY[trait].sample_column, 10 + number)
            rows.append(row)
    data = pd.DataFrame(rows)
    data.loc[0, "raw_box_shot_share"] = np.nan
    data.loc[0, "trait_level_box_shot_share"] = np.nan
    for name in PHYSICAL:
        data.loc[0, f"raw_{name}"] = np.nan
        data.loc[0, f"trait_level_{name}"] = np.nan
    return data


def goalkeeper_profiles():
    """Synthetic goalkeepers plus outfielders that AE3b must ignore."""
    rows = []
    for number in range(20):
        row = {"player_id": 1000 + number, "player_name": f"Keeper {number}",
               "player_position": "G", "minutesPlayed": 900, "season_year": 2025,
               "team_name": "Example FC", "team_id": number, "competition": "la_liga"}
        for trait in GK_TRAITS:
            row[f"raw_{trait}"] = (number + 1) / 10
            row[f"trait_level_{trait}"] = 40 + number
            row.setdefault(TRAITS_BY_KEY[trait].sample_column, 10 + number)
        rows.append(row)
    keepers = pd.DataFrame(rows)
    # Keeper 1000 faced no penalties: the rate is blank, not zero.
    keepers.loc[0, "raw_penalty_save_rate"] = np.nan
    return pd.concat([keepers, sample_profiles()], ignore_index=True)


class AutoencoderTest(unittest.TestCase):
    def test_direct_file_entrypoint(self):
        entrypoint = Path(__file__).resolve().parents[1] / "src/statistics_module/auto_encoder/__main__.py"
        result = subprocess.run(
            [sys.executable, str(entrypoint), "--help"],
            capture_output=True, text=True, check=True, timeout=30,
        )
        self.assertIn("--experiment", result.stdout)

    def test_feature_contract_and_deterministic_stratification(self):
        self.assertEqual((len(TRAITS), len(feature_columns("ae1")), len(feature_columns("ae2")), len(feature_columns("ae3"))), (70, 70, 140, 140))
        self.assertEqual(len(set(TRAITS)), 70)
        self.assertEqual(set(TRAITS), {trait.key for trait in TRAIT_DEFINITIONS if set(trait.positions) & {"D", "M", "F"}})
        players = prepare_profiles(sample_profiles())
        split = assign_splits(players, 42)
        self.assertTrue(split.equals(assign_splits(players, 42)))
        self.assertEqual(set(split), {"train", "validation", "test"})
        self.assertTrue(all(set(split[players["player_position"].eq(p)]) == set(split) for p in "DMF"))

    def test_train_only_scaling_zero_fill_and_physical_mask(self):
        data = sample_profiles()
        processor = ProfilePreprocessor("ae2").fit(data.iloc[1:])
        baseline = processor.settings()["raw_medians_all_outfield"]
        # A validation/test outlier cannot change train-fitted scaling settings.
        data.loc[0, "raw_passes_per90"] = 999999
        transformed = processor.transform(data)
        self.assertEqual(baseline, processor.settings()["raw_medians_all_outfield"])
        self.assertEqual(transformed.inputs.shape, (36, 143))
        self.assertTrue(np.isfinite(transformed.inputs).all())
        raw_box = TRAITS.index("box_shot_share")
        self.assertEqual(transformed.targets[0, raw_box + 70], -1)
        self.assertEqual(transformed.inputs[0, -3:].tolist(), [0, 0, 0])
        for physical in PHYSICAL:
            self.assertEqual(transformed.targets[0, TRAITS.index(physical)], 0)
            self.assertEqual(transformed.targets[0, TRAITS.index(physical) + 70], 0)
        self.assertEqual(transformed.observed[0, raw_box], 1)
        self.assertEqual(transformed.observed[0, TRAITS.index(PHYSICAL[0])], 0)
        self.assertEqual(transformed.observed[0, TRAITS.index(PHYSICAL[0]) + 70], 0)

    def test_global_raw_scaler_is_shared_by_positions(self):
        players = sample_profiles()
        players.loc[players.player_position.eq("F"), "raw_passes_per90"] += 100
        processor = ProfilePreprocessor("ae1").fit(players)
        values = processor.transform(players).targets[:, TRAITS.index("passes_per90")]
        self.assertLess(values[0], values[-1])
        self.assertEqual(len(processor.centers), 70)  # one scaler, not one per position

    def test_global_levels_match_original_formula_with_one_cohort(self):
        train = sample_profiles().iloc[:30].copy()
        processor = GlobalTraitLevels().fit(train)
        actual = processor.transform(train)
        all_one_cohort = train.assign(_outfield_cohort=1, player_position="D")
        for name in TRAITS:
            adjusted = _shrink_to_cohort(
                train[f"raw_{name}"], train[TRAITS_BY_KEY[name].sample_column],
                all_one_cohort, ["_outfield_cohort"],
            )
            expected = 50 + 50 * np.tanh(_robust_scale(adjusted))
            np.testing.assert_allclose(actual[f"trait_level_{name}"], expected, equal_nan=True)
        train.loc[0, "raw_passes_per90"] = 999999
        self.assertNotEqual(
            processor.transform(train).loc[0, "trait_level_passes_per90"],
            actual.loc[0, "trait_level_passes_per90"],
        )
        self.assertEqual(processor.settings()["parameters"]["passes_per90"]["raw_median"],
                         sample_profiles().iloc[:30]["raw_passes_per90"].median())

    def test_decoder_and_masked_loss(self):
        model = PlayerAutoencoder(70)
        self.assertEqual(tuple(model(torch.zeros(3, 73)).shape), (3, 70))
        target = torch.zeros(2, 70)
        observed = torch.ones_like(target)
        observed[:, -1] = 0
        prediction = torch.zeros_like(target)
        prediction[:, -1] = 1000
        self.assertEqual(reconstruction_loss(prediction, target, observed).item(), 0)

    def test_league_mapping_is_train_only_and_unknowns_are_not_a_league(self):
        data = sample_profiles()
        encoder = DomesticLeagueEncoder().fit(pd.concat([data.iloc[:10], data.iloc[12:22]]))
        data.loc[10, "competition"] = "bundesliga"  # cannot change training-team vote
        labels, slugs = encoder.transform(data)
        self.assertEqual(labels.shape, (36, len(DOMESTIC_LEAGUES)))
        self.assertEqual(slugs.iloc[10], "premier_league")
        self.assertEqual(slugs.iloc[24], "unknown")
        self.assertEqual(labels[24].sum(), 0)
        self.assertEqual(labels[10].sum(), 1)
        self.assertEqual(encoder.settings()["teams"]["1"]["league"], "premier_league")

    def test_unknown_leagues_do_not_affect_league_loss(self):
        target = torch.zeros(2, 78)
        target[0, 70] = 1
        mask = torch.ones_like(target)
        mask[1, 70:] = 0  # second player's league is unknown
        pred = torch.zeros_like(target)
        pred[1, 70:] = 1000
        self.assertAlmostEqual(
            reconstruction_loss(pred, target, mask, feature_count=70).item(), 0.25 / 8
        )

    def test_position_search_and_exclude_self(self):
        data = pd.DataFrame({
            "player_id": [1, 2, 3, 4], "player_position": ["D", "D", "D", "F"],
            "split": ["test", "train", "test", "train"],
            "embedding_00": [1, 0.8, -1, 1], "embedding_01": [0, 0.6, 0, 0],
        })
        found = similar_players(data, 1, query_split="test")
        self.assertEqual(found["player_id"].tolist(), [2, 3])
        self.assertEqual(similar_players(data, 1, candidate_split="test")["player_id"].tolist(), [3])

    def test_csv_export_has_all_splits_and_searches(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "profiles.csv"
            sample_profiles().to_csv(source, index=False)
            result = run_experiment(source, "ae1", epochs=2, patience=2, output_directory=root, seed=7)
            saved = pd.read_csv(result["embeddings"])
            self.assertEqual(len(saved), 36)
            self.assertEqual(set(saved["split"]), {"train", "validation", "test"})
            self.assertEqual(len([c for c in saved if c.startswith("embedding_")]), 16)
            query = int(saved.loc[saved["split"].eq("test"), "player_id"].iloc[0])
            self.assertFalse(similar_players(saved, query, query_split="test").empty)
            self.assertTrue(Path(result["settings"]).is_file())
            self.assertTrue(Path(result["checkpoint"]).is_file())

    def test_ae3_export_and_global_level_settings(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "profiles.csv"
            sample_profiles().to_csv(source, index=False)
            result = run_experiment(source, "ae3", epochs=2, output_directory=root)
            saved = pd.read_csv(result["embeddings"])
            self.assertEqual(len(saved), 36)
            self.assertEqual(set(saved["split"]), {"train", "validation", "test"})
            import json
            settings = json.loads(Path(result["settings"]).read_text())
            self.assertEqual(settings["trait_level_source"], "global training-outfield shrinkage and scaling")
            self.assertEqual(len(settings["global_trait_levels"]["parameters"]), 70)

    def test_ae0_position_medians_and_missing_masks(self):
        players = sample_profiles()
        players.loc[players.player_position.eq("F"), "raw_passes_per90"] += 100
        training = players.iloc[1:].copy()
        processor = PositionProfilePreprocessor("ae0a").fit(training)
        feature = TRAITS.index("passes_per90")
        self.assertGreater(processor.centers["F"][feature], processor.centers["D"][feature] + 90)
        baseline = processor.settings()["raw_medians_by_position"]
        players.loc[0, "raw_passes_per90"] = 999999
        prepared = processor.transform(players)
        self.assertEqual(baseline, processor.settings()["raw_medians_by_position"])
        self.assertEqual(prepared.observed[0, TRAITS.index("box_shot_share")], 0)
        self.assertEqual(prepared.targets[0, TRAITS.index("box_shot_share")], 0)
        self.assertTrue(np.isfinite(prepared.inputs).all())

    def test_ae0b_position_levels_are_fit_on_train_only(self):
        players = sample_profiles()
        training = players.iloc[1:].copy()
        levels = PositionTraitLevels().fit(training)
        transformed = levels.transform(training)
        for position in "DMF":
            cohort = training.loc[training.player_position.eq(position)]
            for name in TRAITS:
                adjusted = _shrink_to_cohort(
                    cohort[f"raw_{name}"], cohort[TRAITS_BY_KEY[name].sample_column],
                    cohort, ["player_position"],
                )
                expected = 50 + 50 * np.tanh(_robust_scale(adjusted))
                np.testing.assert_allclose(
                    transformed.loc[cohort.index, f"trait_level_{name}"], expected,
                    equal_nan=True,
                )
        baseline = levels.settings()["positions"]["D"]["passes_per90"]["raw_median"]
        before = levels.transform(players).loc[0, "trait_level_passes_per90"]
        players.loc[0, "raw_passes_per90"] = 999999
        self.assertEqual(levels.settings()["positions"]["D"]["passes_per90"]["raw_median"], baseline)
        self.assertNotEqual(levels.transform(players).loc[0, "trait_level_passes_per90"], before)

    def test_ae0_exports_train_only_position_settings(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "profiles.csv"
            sample_profiles().drop(columns=[f"trait_level_{name}" for name in TRAITS]).to_csv(source, index=False)
            import json
            for experiment in ("ae0a", "ae0b"):
                result = run_experiment(source, experiment, epochs=2, output_directory=root)
                settings = json.loads(Path(result["settings"]).read_text())
                self.assertEqual(set(settings["preprocessing"]["raw_medians_by_position"]), {"D", "M", "F"})
                self.assertEqual(settings["feature_count"], 70 if experiment == "ae0a" else 140)
                self.assertEqual(set(settings["test_loss_by_position"]), {"D", "M", "F"})
                self.assertEqual(len(pd.read_csv(result["embeddings"])), 36)
                if experiment == "ae0b":
                    self.assertEqual(set(settings["position_trait_levels"]["positions"]), {"D", "M", "F"})

    def test_league_trials_export_same_players_with_explicit_unknowns(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "profiles.csv"
            sample_profiles().to_csv(source, index=False)
            for experiment in ("ae1", "ae2", "ae3"):
                result = run_experiment(source, experiment, epochs=1, output_directory=root, league_one_hot=True)
                output = pd.read_csv(result["embeddings"])
                import json
                settings = json.loads(Path(result["settings"]).read_text())
                self.assertEqual(len(output), 36)
                self.assertEqual(set(output.domestic_league), {"premier_league", "la_liga", "unknown"})
                self.assertGreater(settings["known_domestic_leagues_by_split"]["test"], 0)
                self.assertIn("domestic_league", settings["test_loss_by_block"])
                self.assertEqual(settings["architecture"].split("-")[0],
                                 str((70 if experiment == "ae1" else 140) + 3 + 8))
                self.assertTrue(result["embeddings"].endswith(f"{experiment}_league_player_embeddings.csv"))


    def test_ae3b_goalkeeper_contract_and_masked_ratio_blanks(self):
        self.assertEqual(len(feature_columns("ae3b")), 2 * len(GK_TRAITS))
        self.assertNotIn("goals_conceded_per90", GK_TRAITS)
        self.assertTrue(set(GK_MASKED) <= set(GK_TRAITS))
        players = prepare_profiles(goalkeeper_profiles(), "ae3b")
        self.assertTrue(players.player_position.eq("G").all())
        split = assign_splits(players, 42, ("G",))
        train = players.loc[split.eq("train")].copy()
        levels = GlobalTraitLevels(GK_TRAITS).fit(train)
        for column, values in levels.transform(players).items():
            players[column] = values
        processor = ProfilePreprocessor("ae3b").fit(players.loc[split.eq("train")])
        prepared = processor.transform(players)
        index = GK_TRAITS.index("penalty_save_rate")
        blank = players.index[players.player_id.eq(1000)][0]
        self.assertEqual(prepared.inputs.shape[1], 2 * len(GK_TRAITS) + len(GK_MASKED))
        # Masked blank: training median (scaled 0), level 50 (scaled 0), no loss, availability 0.
        self.assertEqual(prepared.targets[blank, index], 0)
        self.assertEqual(prepared.targets[blank, index + len(GK_TRAITS)], 0)
        self.assertEqual(prepared.observed[blank, index], 0)
        self.assertEqual(prepared.observed[blank, index + len(GK_TRAITS)], 0)
        self.assertEqual(prepared.inputs[blank, 2 * len(GK_TRAITS) + GK_MASKED.index("penalty_save_rate")], 0)
        train_values = pd.to_numeric(train["raw_penalty_save_rate"]).dropna()
        self.assertAlmostEqual(processor.centers[index], train_values.median())

    def test_ae3b_export_contains_only_goalkeepers_and_searches(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "profiles.csv"
            goalkeeper_profiles().to_csv(source, index=False)
            result = run_experiment(source, "ae3b", epochs=2, output_directory=root)
            exported = pd.read_csv(result["embeddings"])
            self.assertEqual(len(exported), 20)
            self.assertTrue(exported.player_position.eq("G").all())
            self.assertEqual(set(exported.split), {"train", "validation", "test"})
            ranking = similar_players(exported, 1000, limit=5)
            self.assertEqual(len(ranking), 5)
            self.assertTrue(ranking.player_position.eq("G").all())
            settings = json.loads(Path(result["settings"]).read_text())
            self.assertEqual(settings["global_trait_levels"]["scope"], "all goalkeepers; training players only")
            self.assertEqual(settings["preprocessing"]["masked_features"], list(GK_MASKED))
            with self.assertRaises(ValueError):
                run_experiment(source, "ae3b", epochs=1, output_directory=root, league_one_hot=True)


if __name__ == "__main__":
    unittest.main()
