"""T1–T4 preprocessing, group splits and AE3 context matching."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from statistics_module.team_embedding.experiments import (
    GlobalTeamPreprocessor, club_splits, score_ae3_test, train_one,
)
from statistics_module.team_embedding.features import FEATURES
from statistics_module.team_embedding.search import context_similar_players
from statistics_module.team_embedding.weight_trials import WEIGHTS


def profile(competition, team_id, position="ALL", passes=None, entity_type="team"):
    row = {name: np.nan for name in FEATURES}
    row.update(season_year=2025, competition=competition, entity_type=entity_type,
               entity_id=str(team_id), entity_name=str(team_id), position=position,
               matches_played=38, position_complete=True, profile_complete=True)
    row["passes_per_match"] = passes
    return row


class TeamExperimentTests(unittest.TestCase):
    def test_global_training_median_is_shared_across_positions(self):
        training = pd.DataFrame([profile("premier_league", 1, "D", 0),
                                 profile("premier_league", 2, "F", 100)])
        p = GlobalTeamPreprocessor(True).fit(training)
        column = FEATURES.index("passes_per_match")
        self.assertEqual(p.center[column], 50)
        self.assertEqual(p.scale[column], 50)
        heldout = pd.DataFrame([profile("premier_league", 3, "M", 1000),
                                profile("premier_league", 4, "G", None)])
        inputs, targets, mask = p.transform(heldout)
        self.assertEqual(p.center[column], 50)  # test rows cannot change fit
        self.assertAlmostEqual(targets[0, column], 1)  # clipped at +3 IQR / 3
        self.assertAlmostEqual(targets[0, column + len(FEATURES)], np.tanh(3))
        self.assertEqual(mask[1, column], 0)
        self.assertEqual(targets[1, column], 0)
        self.assertEqual(mask[0, FEATURES.index("expected_goals_per_match")], 0)
        self.assertTrue(np.isfinite(inputs).all())

    def test_all_positions_of_one_club_have_one_split(self):
        whole = pd.DataFrame([profile("premier_league", i, passes=i) for i in range(12)])
        split = club_splits(whole)
        self.assertEqual(set(split.values()), {"train", "validation", "test"})
        self.assertEqual(split, club_splits(whole.sample(frac=1, random_state=1)))
        self.assertEqual(len(split), 12)

    def test_team_training_keeps_league_inference_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [profile("premier_league", i, passes=i + 10) for i in range(12)]
            rows.append(profile("premier_league", "premier_league", passes=15, entity_type="league"))
            pd.DataFrame(rows).to_csv(root / "team_league_embedding_data.csv", index=False)
            settings = train_one(root, "t2", club_splits(pd.DataFrame(rows)), epochs=2)
            embeddings = pd.read_csv(root / "t2_team_league_embeddings.csv")
            self.assertEqual(settings["team_rows"], 12)
            self.assertEqual(settings["league_inference_rows"], 1)
            self.assertEqual(embeddings.loc[embeddings.entity_type.eq("league"), "split"].tolist(), ["inference_only"])
            self.assertIn("trait_level", settings["test_loss_by_block"])
            self.assertEqual(set(settings["reconstruction_loss_by_split"]), {"train", "validation", "test"})
            self.assertAlmostEqual(settings["test_loss"], settings["reconstruction_loss_by_split"]["test"]["total"])
            small = train_one(root, "t2", club_splits(pd.DataFrame(rows)), epochs=2,
                              embedding_size=8, run_label="t2_d08")
            self.assertEqual(small["embedding_size"], 8)
            self.assertTrue((root / "t2_d08_model.pt").exists())
            self.assertEqual(len([c for c in pd.read_csv(root / "t2_d08_team_league_embeddings.csv") if c.startswith("embedding_")]), 8)

    def test_ae3_retrieval_uses_historical_club_and_sums_three_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            module_root = Path(directory)
            root = module_root / "data/processed/2025"
            root.mkdir(parents=True)
            (module_root / "config").mkdir()
            (module_root / "config/competitions.toml").write_text(
                '[[competitions]]\nslug = "premier_league"\nfile_prefix = "PL"\n', encoding="utf-8")
            source = module_root / "data/premier_league"
            source.mkdir(parents=True)
            (source / "PL_25_26_players.csv").write_text(
                "player_id,team_id,team_name\n1,10,Historic A\n2,20,Historic B\n3,10,Historic A\n4,20,Historic B\n", encoding="utf-8")
            dims = [f"embedding_{i:02d}" for i in range(16)]
            e = {name: float(i == 0) for i, name in enumerate(dims)}
            players = [dict(player_id=pid, player_name=f"P{pid}", team_id=99,
                            player_position="D", season_year=2025,
                            split="test" if pid in (1, 2) else "train" if pid == 3 else "validation", **e)
                       for pid in (1, 2, 3, 4)]
            pd.DataFrame(players).to_csv(root / "ae3_player_embeddings.csv", index=False)
            context = [dict(competition="premier_league", entity_type="team", entity_id=str(tid),
                            position="ALL", profile_complete=True, position_complete=True, **e) for tid in (10, 20)]
            context.append(dict(competition="premier_league", entity_type="league",
                                entity_id="premier_league", position="ALL", profile_complete=True,
                                position_complete=True, **e))
            pd.DataFrame(context).to_csv(root / "t1_team_league_embeddings.csv", index=False)
            result = score_ae3_test(root, module_root, "t1")
            embedded = pd.read_csv(root / result["embeddings"])
            self.assertEqual(result["queries_with_context"], 2)
            self.assertEqual(result["coverage"]["ae3_current_team_mismatch"], 2)
            self.assertEqual(result["embedding_rows"], 4)
            self.assertEqual(set(embedded.split), {"train", "validation", "test"})
            self.assertEqual(embedded.loc[embedded.player_id.eq(1), "team_id"].iloc[0], 10)
            self.assertAlmostEqual(context_similar_players(embedded, 1).iloc[0]["similarity_score"], 3)
            self.assertEqual(len(context_similar_players(embedded, 1, candidate_split="test")), 1)
            self.assertTrue({"player_embedding_00", "team_embedding_00", "league_embedding_00"}.issubset(embedded))
            inspector = Path(__file__).resolve().parent / "try_auto_encoder_similarity.py"
            inspected = subprocess.run(
                [sys.executable, str(inspector), str(root / result["embeddings"]), "--player-id", "1"],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(inspected.returncode, 0, inspected.stderr)
            self.assertIn("similarity_score", inspected.stdout)
            self.assertIn("Historic A", inspected.stdout)
            player_only = score_ae3_test(root, module_root, "t1", weights=(1, 0, 0), variant="player_only")
            player_embedded = pd.read_csv(root / player_only["embeddings"])
            self.assertAlmostEqual(context_similar_players(player_embedded, 1).iloc[0]["similarity_score"], 1)
            self.assertFalse((root / "t1_ae3_test_recommendations.csv").exists())
            wide = {f"embedding_{i:02d}": float(i == 0) for i in range(32)}
            small = {f"embedding_{i:02d}": float(i == 0) for i in range(8)}
            pd.DataFrame([{**p, **wide} for p in players]).drop(columns=dims[16:], errors="ignore").to_csv(
                root / "ae3_d32_player_embeddings.csv", index=False)
            pd.DataFrame([{**row, **small} for row in context]).drop(
                columns=dims[8:], errors="ignore").to_csv(root / "t1_d08_team_league_embeddings.csv", index=False)
            mixed = score_ae3_test(root, module_root, "t1", player_label="ae3_d32", context_label="t1_d08")
            mixed_csv = pd.read_csv(root / mixed["embeddings"])
            self.assertEqual(mixed["player_embedding_size"], 32)
            self.assertEqual(mixed["team_league_embedding_size"], 8)
            self.assertEqual(len([c for c in mixed_csv if c.startswith("player_embedding_")]), 32)
            self.assertEqual(len([c for c in mixed_csv if c.startswith("team_embedding_")]), 8)
            self.assertAlmostEqual(context_similar_players(mixed_csv, 1).iloc[0]["similarity_score"], 3)
            with self.assertRaisesRegex(ValueError, "Weights must be"):
                score_ae3_test(root, module_root, "t1", weights=(0, 0, 0), variant="invalid")

    def test_weight_presets_are_fixed_and_normalized(self):
        self.assertEqual(len(WEIGHTS), 6)
        self.assertEqual(WEIGHTS["w0_player_only"], (1, 0, 0))
        for weights in WEIGHTS.values():
            self.assertAlmostEqual(sum(weights), 1)
            self.assertTrue(all(weight >= 0 for weight in weights))


if __name__ == "__main__":
    unittest.main()
