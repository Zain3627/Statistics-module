"""Checks for the v2 domestic cohort rules and the positions import."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from statistics_module.data_preparation.domestic_cohort import main_club_rows, resolve_positions
from statistics_module.team_embedding.experiments import historical_assignments
from statistics_module.team_embedding.pipeline import read_rows, write_rows


class DomesticCohortTests(unittest.TestCase):
    def test_main_club_is_most_minutes_then_appearances_then_lowest_team(self):
        rows = pd.DataFrame([
            dict(player_id="1", team_id="20", competition="la_liga", minutesPlayed=900, appearances=10),
            dict(player_id="1", team_id="10", competition="serie_a", minutesPlayed=1200, appearances=14),
            dict(player_id="2", team_id="30", competition="la_liga", minutesPlayed=500, appearances=6),
            dict(player_id="2", team_id="31", competition="la_liga", minutesPlayed=500, appearances=8),
            dict(player_id="3", team_id="41", competition="ligue_1", minutesPlayed=600, appearances=7),
            dict(player_id="3", team_id="40", competition="ligue_1", minutesPlayed=600, appearances=7),
        ])
        chosen = main_club_rows(rows).set_index("player_id")
        self.assertEqual(chosen.loc["1", "competition"], "serie_a")
        self.assertEqual(chosen.loc["2", "team_id"], "31")
        self.assertEqual(chosen.loc["3", "team_id"], "40")
        self.assertEqual(chosen.loc["1", "domestic_rows"], 2)

    def test_positions_prefer_metadata_then_researched_supplement(self):
        players = pd.DataFrame({"player_id": ["1", "2", "3"]})
        metadata = pd.DataFrame({"player_id": ["1", "3"], "player_position": ["D", "nan"]})
        supplement = pd.DataFrame({"player_id": ["1", "2"], "player_position": ["M", "g"]})
        self.assertEqual(resolve_positions(players, metadata, supplement).tolist()[:2], ["D", "G"])
        self.assertTrue(pd.isna(resolve_positions(players, metadata, supplement).iloc[2]))

    def test_context_lookup_uses_same_most_minutes_club(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config").mkdir()
            (root / "config/competitions.toml").write_text(
                '[[competitions]]\nslug = "premier_league"\nfile_prefix = "PL"\n'
                '[[competitions]]\nslug = "serie_a"\nfile_prefix = "serie"\n', encoding="utf-8")
            for slug, prefix, team, minutes in (("premier_league", "PL", "5", 300), ("serie_a", "serie", "9", 1300)):
                write_rows(root / f"data/{slug}/{prefix}_25_26_players.csv",
                           [dict(player_id="7", team_id=team, team_name=f"Club {team}", minutesPlayed=minutes)],
                           ["player_id", "team_id", "team_name", "minutesPlayed"])
            self.assertEqual(historical_assignments(root)[7], {("serie_a", "9", "Club 9")})

    def test_import_appends_new_ids_and_never_overwrites(self):
        script = Path(__file__).resolve().parents[1] / "src/statistics_module/team_embedding/research_positions.py"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "src/statistics_module"
            source.mkdir(parents=True)
            for item in (Path(__file__).resolve().parents[1] / "src/statistics_module").iterdir():
                target = source / item.name
                if item.is_dir():
                    subprocess.run(["cp", "-r", str(item), str(target)], check=True)
                else:
                    target.write_bytes(item.read_bytes())
            fields = ["player_id", "player_name", "player_position", "source_url", "notes"]
            supplement = root / "data/processed/2025/players_position.csv"
            write_rows(supplement, [dict(player_id="1", player_name="Known", player_position="D"),
                                    dict(player_id="2", player_name="Blank", player_position="")], fields)
            sheet = root / "sheet.csv"
            write_rows(sheet, [dict(player_id="1", player_name="Known", player_position="F"),
                               dict(player_id="2", player_name="Blank", player_position="m"),
                               dict(player_id="3", player_name="New", player_position="G")], fields)
            subprocess.run([sys.executable, str(root / "src" / script.relative_to(script.parents[2])),
                            "--import-file", str(sheet)], check=True, capture_output=True, timeout=60)
            result = {row["player_id"]: row["player_position"] for row in read_rows(supplement)}
            self.assertEqual(result, {"1": "D", "2": "M", "3": "G"})


if __name__ == "__main__":
    unittest.main()
