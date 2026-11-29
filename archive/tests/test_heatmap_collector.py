"""Focused offline check of season match discovery and heatmap caching."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from statistics_module.data_preparation.match_heatmaps import cached_partial_matches, collect
from statistics_module.data_preparation.heatmaps import HeatmapLoader


class FakeResponse:
    def __init__(self, status_code, payload, headers=None):
        self.status_code = status_code
        self.payload = payload
        self.headers = headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise AssertionError(f"Unexpected HTTP {self.status_code}")

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self):
        self.headers = {}
        self.calls = []

    def get(self, url, timeout):
        self.calls.append(url)
        if url.endswith("/unique-tournament/17/seasons"):
            return FakeResponse(200, {"seasons": [{"id": 900, "year": "25/26"}]})
        if url.endswith("/unique-tournament/17/season/900/events/last/0"):
            return FakeResponse(200, {"events": [{"id": 55, "status": {"type": "finished"}}],
                                      "hasNextPage": False})
        if url.endswith("/event/55/lineups"):
            return FakeResponse(200, {"home": {"players": [{"player": {"id": 123}}]},
                                      "away": {"players": [{"player": {"id": 456}}]}})
        if url.endswith("/event/55/player/123/heatmap"):
            return FakeResponse(200, {"heatmap": [{"x": 20, "y": 60}, {"x": 40, "y": 80}]})
        if url.endswith("/event/55/player/456/heatmap"):
            return FakeResponse(404, {})
        raise AssertionError(f"Unexpected URL: {url}")


class HeatmapCollectorTest(unittest.TestCase):
    def test_cached_partial_matches_only_uses_finished_events_in_selected_season(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            matches = root / "matches" / "17"
            (matches / "900").mkdir(parents=True)
            (matches / "seasons.json").write_text('{"seasons":[{"id":900,"year":"25/26"}]}')
            (matches / "900" / "events_last_0.json").write_text(
                '{"events":[{"id":55,"status":{"type":"finished"}},'
                '{"id":56,"status":{"type":"finished"}},'
                '{"id":57,"status":{"type":"inprogress"}}]}'
            )
            for player, event, points in [(123, 55, True), (456, 56, True), (789, 57, True)]:
                path = root / str(player) / f"event_{event}.json"
                path.parent.mkdir()
                path.write_text('{"heatmap":[{"x":20,"y":30}]}' if points else "{}")
            loader = SimpleNamespace(competitions=[{"slug": "premier_league", "tournament_id": 17}])
            partial = cached_partial_matches(2025, loader, HeatmapLoader(root), {55})
            self.assertEqual(partial["event_id"].tolist(), [56])
            self.assertEqual(partial["players_with_heatmaps"].tolist(), [1])

    def test_http3_transport_keeps_accepted_default_curl_headers(self):
        with tempfile.TemporaryDirectory() as temporary:
            client = HeatmapLoader(Path(temporary), fetch=True, delay=0,
                                   transport="curl-http3")
            completed = SimpleNamespace(
                returncode=0, stdout=b'{"seasons":[]}\n__SOFASCORE_STATUS__200',
                stderr=b"",
            )
            with patch("statistics_module.data_preparation.heatmaps.subprocess.run",
                       return_value=completed) as run:
                payload = client._json(Path(temporary) / "seasons.json", "/seasons")
            self.assertEqual(payload, {"seasons": []})
            command = run.call_args.args[0]
            self.assertIn("--http3-only", command)
            self.assertNotIn("--header", command)

    def test_rate_limit_retries_but_forbidden_stops(self):
        with tempfile.TemporaryDirectory() as temporary:
            session = FakeSession()
            replies = [
                FakeResponse(429, {}, {"Retry-After": "2"}),
                FakeResponse(200, {"seasons": []}),
            ]
            session.get = lambda url, timeout: replies.pop(0)
            client = HeatmapLoader(Path(temporary), fetch=True, delay=0, session=session)
            with patch("statistics_module.data_preparation.heatmaps.time.sleep") as sleep:
                self.assertEqual(client._json(Path(temporary) / "seasons.json", "/seasons"), {"seasons": []})
            sleep.assert_called_once_with(2.0)

            denied = FakeSession()
            denied.calls = []
            def forbidden(url, timeout):
                denied.calls.append(url)
                return FakeResponse(403, {})
            denied.get = forbidden
            client = HeatmapLoader(Path(temporary), fetch=True, delay=0, session=denied)
            with self.assertRaises(PermissionError):
                client._json(Path(temporary) / "other.json", "/other")
            self.assertEqual(len(denied.calls), 1)

            denied.get = lambda url, timeout: FakeResponse(403, {"error": {"reason": "challenge"}})
            with self.assertRaisesRegex(PermissionError, "reason: challenge"):
                client._json(Path(temporary) / "challenge.json", "/challenge")

    def test_collects_match_lineup_heatmaps_and_resumes_from_cache(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_dir = root / "premier_league"
            source_dir.mkdir()
            pd.DataFrame({"player_id": [123, 456]}).to_csv(
                source_dir / "PL_25_26_players.csv", index=False,
            )
            loader = SimpleNamespace(
                scouting_season_years=[2025, 2026], data_dir=root,
                filename_template="{file_prefix}_{season}_players.csv",
                competitions=[{"slug": "premier_league", "file_prefix": "PL", "tournament_id": 17}],
            )
            session = FakeSession()
            heatmaps = HeatmapLoader(root / "heatmaps", fetch=True, delay=0, session=session)
            with patch("statistics_module.data_preparation.match_heatmaps.CsvScoutingDataLoader", return_value=loader), \
                 patch("statistics_module.data_preparation.match_heatmaps.season_directory", return_value=root / "processed"):
                first = collect(season_year=2025, max_matches=1, heatmap_loader=heatmaps)
                request_count = len(session.calls)
                second = collect(season_year=2025, max_matches=1, heatmap_loader=heatmaps)
            self.assertEqual(request_count, 5)
            self.assertEqual(len(session.calls), request_count)
            self.assertEqual(first.iloc[0]["players_with_heatmaps"], 1)
            self.assertEqual(second.iloc[0]["players_with_heatmaps"], 1)
            summary = HeatmapLoader(root / "heatmaps").summarize_players(
                pd.Series([123]), {55},
            )
            self.assertEqual(summary.iloc[0]["heatmap_matches"], 1)
            self.assertEqual(summary.iloc[0]["heatmap_points"], 2)
            self.assertAlmostEqual(summary.iloc[0]["heatmap_mean_x"], 30)

    def test_completed_matches_are_checkpointed_before_forbidden_response(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_dir = root / "premier_league"
            source_dir.mkdir()
            pd.DataFrame({"player_id": [123]}).to_csv(
                source_dir / "PL_25_26_players.csv", index=False,
            )
            loader = SimpleNamespace(
                scouting_season_years=[2025], data_dir=root,
                filename_template="{file_prefix}_{season}_players.csv",
                competitions=[{"slug": "premier_league", "file_prefix": "PL", "tournament_id": 17}],
            )
            session = FakeSession()
            original_get = session.get
            blocked = True

            def get(url, timeout):
                if url.endswith("/events/last/0"):
                    return FakeResponse(200, {"events": [
                        {"id": 55, "status": {"type": "finished"}},
                        {"id": 56, "status": {"type": "finished"}},
                    ], "hasNextPage": False})
                if url.endswith("/event/56/lineups"):
                    return FakeResponse(200, {"home": {"players": [{"player": {"id": 123}}]}})
                if url.endswith("/event/56/player/123/heatmap"):
                    return FakeResponse(403 if blocked else 200, {"heatmap": [{"x": 30, "y": 40}]})
                return original_get(url, timeout)

            session.get = get
            heatmaps = HeatmapLoader(root / "heatmaps", fetch=True, delay=0, session=session)
            manifest_path = root / "processed" / "last_season_heatmap_matches.csv"
            with patch("statistics_module.data_preparation.match_heatmaps.CsvScoutingDataLoader", return_value=loader), \
                 patch("statistics_module.data_preparation.match_heatmaps.season_directory", return_value=root / "processed"):
                with self.assertRaises(PermissionError):
                    collect(season_year=2025, heatmap_loader=heatmaps)
                self.assertEqual(pd.read_csv(manifest_path)["event_id"].tolist(), [55])
                blocked = False
                resumed = collect(season_year=2025, heatmap_loader=heatmaps)
            self.assertEqual(resumed["event_id"].tolist(), [55, 56])


if __name__ == "__main__":
    unittest.main()
