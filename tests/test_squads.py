import os
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import pandas as pd

from statistics_module import config as config_module
from statistics_module.config import load_config
from statistics_module.db import squads as squads_db
from statistics_module.pipelines import squads


def player(pid, team_id=42, team="Arsenal", **extra):
    base = {"id": pid, "name": f"P{pid}", "slug": f"p{pid}", "shortName": f"P. {pid}", "firstName": "First",
            "lastName": "", "position": "M", "jerseyNumber": "8", "shirtNumber": 8,
            "dateOfBirth": "1998-06-04T00:00:00+00:00", "dateOfBirthTimestamp": 896918400, "height": 180,
            "preferredFoot": "Right", "country": {"name": "Sweden"}, "proposedMarketValue": 1000,
            "proposedMarketValueRaw": {"value": 52000000, "currency": "EUR"}, "contractUntilTimestamp": 1909008000,
            "team": {"id": team_id, "name": team, "slug": team.lower(), "shortName": team[:3], "nameCode": "ARS",
                     "country": {"name": "England"}}}
    base.update(extra)
    return base


class FakeClient:
    def __init__(self, squads_by_team, fail_on=None):
        self.squads = squads_by_team
        self.fail_on = fail_on
        self.requested = []

    def team_players(self, team_id):
        if team_id == self.fail_on:
            self.fail_on = None
            raise ConnectionError("network down")
        self.requested.append(team_id)
        return self.squads[team_id]


class ConfigTests(unittest.TestCase):
    def test_squads_leagues_are_domestic_and_ordered(self):
        config = load_config()
        self.assertEqual(config.squads.leagues[0], "premier_league")
        self.assertEqual(len(config.squads.leagues), 10)
        self.assertTrue(all(config.competition(s).type == "domestic_league" for s in config.squads.leagues))
        self.assertEqual(config.squads.season, 2026)

    def test_continental_slug_is_rejected(self):
        competitions = load_config().historical.competitions
        with self.assertRaises(ValueError):
            config_module._squads({"leagues": ["uefa_champions_league"]}, competitions)
        with self.assertRaises(ValueError):
            config_module._squads({"leagues": ["unknown"]}, competitions)


class ParsingTests(unittest.TestCase):
    def test_fields_are_normalised(self):
        entries = [{"team_id": 42, "fetched_at": "2026-11-28T10:00:00+00:00", "players": [
            player(1),
            player(2, preferredFoot="left", position="AM", dateOfBirth=None, height=0, jerseyNumber="",
                   shirtNumber=None, proposedMarketValueRaw=None, contractUntilTimestamp=None),
        ]}]
        teams, players, memberships, duplicates = squads.squad_frames(entries)
        self.assertEqual(teams.iloc[0].to_dict(), {"source_id": 42, "name": "Arsenal", "slug": "arsenal",
                                                   "short_name": "Ars", "name_code": "ARS", "country": "England"})
        first, second = players.iloc[0], players.iloc[1]
        self.assertEqual((first.date_of_birth, first.height_cm, first.preferred_foot, first.position, first.country),
                         ("1998-06-04", 180, "Right", "M", "Sweden"))
        self.assertTrue(pd.isna(first.last_name))  # empty string -> NULL
        self.assertEqual(second.date_of_birth, "1998-06-04")  # from the timestamp
        self.assertTrue(pd.isna(second.preferred_foot))
        self.assertTrue(pd.isna(second.position))
        self.assertTrue(pd.isna(second.height_cm))
        m1, m2 = memberships.iloc[0], memberships.iloc[1]
        self.assertEqual((m1.jersey_number, m1.market_value, m1.contract_until), (8, 52000000, "2030-06-30"))
        self.assertTrue(pd.isna(m2.jersey_number) and pd.isna(m2.contract_until))
        self.assertEqual(m2.market_value, 1000)
        self.assertEqual(duplicates, 0)

    def test_player_in_two_squads_keeps_first(self):
        entries = [{"team_id": 42, "fetched_at": "t", "players": [player(1)]},
                   {"team_id": 17, "fetched_at": "t", "players": [player(1, team_id=17, team="City")]}]
        _, players, memberships, duplicates = squads.squad_frames(entries)
        self.assertEqual((len(players), len(memberships), duplicates), (1, 1, 1))
        self.assertEqual(memberships.iloc[0].team_source_id, 42)


class CacheAndRunTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        config = load_config()
        self.config = replace(config, settings=replace(config.settings, data_dir=Path(self.folder.name)))
        self.clubs = [(42, "Arsenal"), (17, "City"), (33, "Spurs")]
        self.client = FakeClient({42: [player(1)], 17: [player(2, 17, "City")], 33: [player(3, 33, "Spurs")]})
        self.uploads = []
        patches = [
            mock.patch.object(squads_db, "league_clubs", return_value=(2026, self.clubs)),
            mock.patch.object(squads_db, "upload_squads", side_effect=self._upload),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.connection = mock.MagicMock()

    def tearDown(self):
        self.folder.cleanup()

    def _upload(self, connection, teams, players, memberships):
        self.uploads.append((teams, players, memberships))
        return squads_db.SquadCounts(len(teams), 0, len(players), 0, len(memberships))

    def cache(self):
        return squads.SquadCache(squads.league_cache_dir(self.config.settings.data_dir, "premier_league"), 7 * 86400)

    def test_interrupted_run_resumes_with_missing_clubs_only(self):
        self.client.fail_on = 33
        with self.assertRaises(ConnectionError):
            squads.run(self.connection, self.config, 1, client_factory=lambda: self.client)
        self.assertEqual(self.uploads, [])
        self.assertEqual(self.client.requested, [42, 17])
        summary = squads.run(self.connection, self.config, 1, client_factory=lambda: self.client)
        self.assertEqual(self.client.requested, [42, 17, 33])  # only Spurs requested again
        self.assertEqual(len(self.uploads[0][2]), 3)
        self.assertEqual(summary["memberships_written"], 3)
        self.assertEqual(self.cache().uploaded()["league"], "premier_league")
        saved = pd.read_csv(squads.squads_file_path(self.config.settings.data_dir, 2026, "premier_league"))
        self.assertEqual(len(saved), 3)
        self.assertEqual(saved.columns[:5].tolist(),
                         ["team_source_id", "team_name", "player_source_id", "player_name", "player_position"])
        self.assertEqual(sorted(saved.team_name), ["Arsenal", "City", "Spurs"])
        self.assertIn("player_date_of_birth", saved.columns)
        self.assertIn("market_value", saved.columns)

    def test_stale_cache_and_refresh_are_requested_again(self):
        squads.run(self.connection, self.config, 1, client_factory=lambda: self.client)
        self.client.requested.clear()
        squads.run(self.connection, self.config, 1, client_factory=lambda: self.client)
        self.assertEqual(self.client.requested, [])  # all cached
        old = time.time() - 8 * 86400
        os.utime(self.cache().path(17), (old, old))
        squads.run(self.connection, self.config, 1, client_factory=lambda: self.client)
        self.assertEqual(self.client.requested, [17])
        squads.run(self.connection, self.config, 1, refresh=True, client_factory=lambda: self.client)
        self.assertEqual(self.client.requested, [17, 42, 17, 33])

    def test_index_out_of_range(self):
        with self.assertRaises(SystemExit):
            squads.run(self.connection, self.config, 11, client_factory=lambda: self.client)
        with self.assertRaises(SystemExit):
            squads.run(self.connection, self.config, 0, client_factory=lambda: self.client)

    def test_league_without_stats_stops(self):
        squads_db.league_clubs.return_value = (None, [])
        with self.assertRaises(SystemExit) as raised:
            squads.run(self.connection, self.config, 1, client_factory=lambda: self.client)
        self.assertIn("current_stats", str(raised.exception))

    def test_configured_season_selects_clubs(self):
        squads.run(self.connection, self.config, 2, client_factory=lambda: self.client)
        self.assertEqual(squads_db.league_clubs.call_args.args[1:], ("la_liga", 2026))


class MenuTests(unittest.TestCase):
    def test_asks_until_valid_index(self):
        statuses = [squads.LeagueStatus(1, "premier_league", "Premier League", 20, 5, None),
                    squads.LeagueStatus(2, "la_liga", "La Liga", 20, 0, "2026-11-28T10:00:00+00:00")]
        answers = iter(["", "9", "x", "2"])
        with mock.patch("builtins.print") as printed:
            self.assertEqual(squads.ask_index(statuses, read=lambda prompt: next(answers)), 2)
        output = "\n".join(str(call.args[0]) for call in printed.call_args_list if call.args)
        self.assertIn("Premier League", output)
        self.assertIn("La Liga", output)


if __name__ == "__main__":
    unittest.main()
