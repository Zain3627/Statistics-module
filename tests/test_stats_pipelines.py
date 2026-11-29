import json
import os
import tempfile
import time
import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import pandas as pd

from statistics_module.config import load_config
from statistics_module.db import football
from statistics_module.pipelines import current_stats
from statistics_module.pipelines import stats_common as common


def _row(player_id, team_id=9, team="PSG"):
    return {"player": {"id": player_id, "name": f"P{player_id}", "slug": f"p{player_id}"},
            "team": {"id": team_id, "name": team}, "goals": 1.0}


class PagedClient:
    """Fake SofaScore client serving `pages` pages of 2 rows; can fail on a given offset once."""

    def __init__(self, pages=3, fail_at=None):
        self.pages = pages
        self.fail_at = fail_at
        self.requested: list[int] = []
        self.season_calls = 0

    def statistics_page(self, tournament_id, season_id, fields, offset, page_limit):
        if offset == self.fail_at:
            self.fail_at = None
            raise ConnectionError("network down")
        self.requested.append(offset)
        page = offset // page_limit + 1
        return {"page": page, "pages": self.pages,
                "results": [_row(offset + 1), _row(offset + 2)]}

    def seasons(self, tournament_id):
        self.season_calls += 1
        return [{"id": 900, "year": "26/27"}, {"id": 800, "year": "25/26"}]


class PageCacheTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.cache = common.PageCache(Path(self.folder.name) / "cache")

    def tearDown(self):
        self.folder.cleanup()

    def test_interrupted_download_resumes_from_last_saved_page(self):
        client = PagedClient(pages=3, fail_at=200)
        with self.assertRaises(ConnectionError):
            common.download_statistics(client, 1, 2, ["goals"], 100, self.cache)
        self.assertEqual(client.requested, [0, 100])
        self.assertEqual(len(self.cache.pages()), 2)

        rows = common.download_statistics(client, 1, 2, ["goals"], 100, self.cache)
        self.assertEqual(client.requested, [0, 100, 200])  # only the missing page was requested
        uninterrupted = common.download_statistics(PagedClient(pages=3), 1, 2, ["goals"], 100,
                                                   common.PageCache(Path(self.folder.name) / "other"))
        self.assertEqual(rows, uninterrupted)

    def test_old_cache_is_discarded_when_max_age_set(self):
        common.download_statistics(PagedClient(pages=2), 1, 2, ["goals"], 100, self.cache)
        old = time.time() - 13 * 3600
        for page in self.cache.pages():
            os.utime(page, (old, old))
        client = PagedClient(pages=2)
        common.download_statistics(client, 1, 2, ["goals"], 100, self.cache, max_age_seconds=12 * 3600)
        self.assertEqual(client.requested, [0, 100])

    def test_without_max_age_old_cache_is_reused(self):
        common.download_statistics(PagedClient(pages=2), 1, 2, ["goals"], 100, self.cache)
        old = time.time() - 30 * 24 * 3600
        for page in self.cache.pages():
            os.utime(page, (old, old))
        client = PagedClient(pages=2)
        common.download_statistics(client, 1, 2, ["goals"], 100, self.cache)
        self.assertEqual(client.requested, [])

    def test_duplicate_rows_across_pages_are_removed(self):
        rows = [_row(1), _row(2), _row(1), _row(1, team_id=10, team="Lyon")]
        self.assertEqual(len(common.dedupe_rows(rows)), 3)

    def test_corrupt_page_is_refetched(self):
        self.cache.directory.mkdir(parents=True)
        self.cache.path(0).write_text("{not json", encoding="utf-8")
        client = PagedClient(pages=1)
        common.download_statistics(client, 1, 2, ["goals"], 100, self.cache)
        self.assertEqual(client.requested, [0])


class CurrentStatsTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.data = Path(self.folder.name)
        config = load_config()
        competitions = tuple(c for c in config.historical.competitions if c.slug in {"premier_league", "ligue_1"})
        self.config = replace(config, settings=replace(config.settings, data_dir=self.data),
                              historical=replace(config.historical, competitions=competitions))
        self.connection = mock.MagicMock()
        self.uploads = []
        self.season_states = {}
        patches = [
            mock.patch.object(current_stats, "last_finished_start_year", return_value=2025),
            mock.patch.object(football, "competitions_by_slug", return_value={
                "premier_league": football.DbCompetition(1, "premier_league", 17),
                "ligue_1": football.DbCompetition(2, "ligue_1", 34)}),
            mock.patch.object(football, "competition_season_state",
                              side_effect=lambda conn, cid, year: self.season_states.get(cid)),
            mock.patch.object(football, "upsert_competition_season", side_effect=self._upsert),
            mock.patch.object(football, "replace_competition_season_stats", side_effect=self._replace),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def tearDown(self):
        self.folder.cleanup()

    def _upsert(self, connection, competition_id, source_id, year, label, is_active):
        self.assertTrue(is_active)
        self.assertEqual((source_id, year, label), (900, 2026, "26/27"))
        return 70 + competition_id

    def _replace(self, connection, season_id, frame, captured_at):
        self.uploads.append(season_id)
        return football.LoadCounts(len(frame), 0, len(frame), 0), 0

    def run_pipeline(self, client, **kwargs):
        return current_stats.run(self.connection, self.config, 2026, client_factory=lambda: client, **kwargs)

    def test_full_run_uploads_saves_files_and_clears_cache(self):
        client = PagedClient(pages=2)
        outcomes = self.run_pipeline(client)
        self.assertEqual([o.status for o in outcomes], ["downloaded and uploaded"] * 2)
        self.assertEqual(self.uploads, [71, 72])
        self.assertEqual(len(pd.read_csv(common.raw_stats_path(self.data, 2026, "ligue_1"))), 4)
        self.assertFalse((self.data / "cache" / "current" / "2026").exists())

    def test_interrupted_run_resumes(self):
        # Premier League (first) uploads, Ligue 1 fails on its second page.
        client = PagedClient(pages=2)
        original = client.statistics_page
        calls = {"n": 0}

        def flaky(*args):
            calls["n"] += 1
            if calls["n"] == 4:
                raise ConnectionError("network down")
            return original(*args)

        client.statistics_page = flaky
        with self.assertRaises(ConnectionError):
            self.run_pipeline(client)
        state = json.loads((self.data / "cache/current/2026/state.json").read_text())
        self.assertEqual(state["loaded"], ["premier_league"])
        self.assertEqual(len(common.PageCache(common.page_cache_dir(self.data, "current", 2026, "ligue_1")).pages()), 1)

        resumed_client = PagedClient(pages=2)
        outcomes = self.run_pipeline(resumed_client)
        self.assertEqual(outcomes[0].status, "already uploaded in this run")
        self.assertEqual(outcomes[1].status, "downloaded and uploaded")
        self.assertEqual(resumed_client.requested, [100])  # only Ligue 1's missing page
        self.assertEqual(self.uploads, [71, 72])

    def test_fresh_discards_unfinished_run(self):
        run_dir = self.data / "cache/current/2026"
        run_dir.mkdir(parents=True)
        (run_dir / "state.json").write_text(json.dumps(
            {"started_at": datetime.now(timezone.utc).isoformat(), "loaded": ["premier_league"]}))
        outcomes = self.run_pipeline(PagedClient(pages=1), fresh=True)
        self.assertEqual([o.status for o in outcomes], ["downloaded and uploaded"] * 2)

    def test_stale_run_state_is_not_resumed(self):
        run_dir = self.data / "cache/current/2026"
        run_dir.mkdir(parents=True)
        old = (datetime.now(timezone.utc) - timedelta(hours=13)).isoformat()
        (run_dir / "state.json").write_text(json.dumps({"started_at": old, "loaded": ["premier_league"]}))
        outcomes = self.run_pipeline(PagedClient(pages=1))
        self.assertEqual(outcomes[0].status, "downloaded and uploaded")

    def test_closed_season_and_missing_season_are_skipped(self):
        self.season_states = {1: False}
        client = PagedClient(pages=1)
        client.seasons = lambda tournament_id: [{"id": 800, "year": "25/26"}]
        outcomes = self.run_pipeline(client)
        self.assertEqual(outcomes[0].status, "season closed (is_active = false)")
        self.assertEqual(outcomes[1].status, "season not on SofaScore yet")
        self.assertEqual(self.uploads, [])

    def test_finished_year_is_refused(self):
        with self.assertRaises(SystemExit):
            current_stats.run(self.connection, self.config, 2025, client_factory=lambda: PagedClient())

    def test_excluded_clubs_are_dropped_before_upload(self):
        config = replace(self.config, excluded_clubs={2026: {"ligue_1": frozenset({"PSG"})}})
        frames = []
        with mock.patch.object(football, "replace_competition_season_stats",
                               side_effect=lambda c, s, frame, t: (frames.append(frame), (football.LoadCounts(len(frame), 0, 0, 0), 0))[1]):
            current_stats.run(self.connection, config, 2026, ["ligue_1"], client_factory=lambda: PagedClient(pages=1))
        self.assertEqual(len(frames[0]), 0)



class ExcludedClubRowsTests(unittest.TestCase):
    def test_queries_each_year_and_competition(self):
        connection = mock.MagicMock()
        connection.execute.return_value.fetchall.return_value = [(1, 2, 3, "P", "T", "ligue_1", 2023)]
        rows = football.find_excluded_club_rows(connection, {
            2024: {"ligue_1": frozenset({"USL Dunkerque"})},
            2023: {"ligue_1": frozenset({"Rodez AF", "Paris FC"})}})
        params = [call.args[1] for call in connection.execute.call_args_list]
        self.assertEqual(params, [[2023, "ligue_1", ["Paris FC", "Rodez AF"]], [2024, "ligue_1", ["USL Dunkerque"]]])
        self.assertEqual(len(rows), 2)

    def test_delete_uses_full_primary_key(self):
        connection = mock.MagicMock()
        connection.execute.return_value.rowcount = 1
        self.assertEqual(football.delete_stats_rows(connection, [(1, 2, 3, "P", "T", "ligue_1", 2023)]), 1)
        self.assertEqual(connection.execute.call_args.args[1], [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
