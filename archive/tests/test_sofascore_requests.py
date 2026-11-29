"""Test pacing, rate-limit handling, and access denial without network access."""

import unittest
from unittest.mock import Mock, patch

import requests

from statistics_module.data_preparation.sofascore_requests import SofaScoreRequests


def response(status, headers=None):
    result = Mock(status_code=status, headers=headers or {})
    result.raise_for_status.side_effect = (None if status < 400 else RuntimeError(str(status)))
    return result


class SofaScoreRequestsTest(unittest.TestCase):
    def test_spaces_successful_requests(self):
        clock = [10.0]
        def sleep(seconds):
            clock[0] += seconds

        with patch("statistics_module.data_preparation.sofascore_requests.time.monotonic", side_effect=lambda: clock[0]), \
             patch("statistics_module.data_preparation.sofascore_requests.time.sleep", side_effect=sleep) as pause, \
             patch("statistics_module.data_preparation.sofascore_requests.requests.get", return_value=response(200)) as get:
            client = SofaScoreRequests(3, transport="requests")
            client.get("https://example.test/seasons")
            client.get("https://example.test/statistics")
        pause.assert_called_once_with(3)
        self.assertEqual(get.call_count, 2)
        self.assertEqual(get.call_args.kwargs["timeout"], 30)

    def test_retries_429_using_retry_after(self):
        clock = [10.0]
        def sleep(seconds):
            clock[0] += seconds

        with patch("statistics_module.data_preparation.sofascore_requests.time.monotonic", side_effect=lambda: clock[0]), \
             patch("statistics_module.data_preparation.sofascore_requests.time.sleep", side_effect=sleep) as pause, \
             patch("statistics_module.data_preparation.sofascore_requests.requests.get", side_effect=[response(429, {"Retry-After": "8"}), response(200)]) as get:
            SofaScoreRequests(3, transport="requests").get("https://example.test/seasons")
        pause.assert_called_once_with(8)
        self.assertEqual(get.call_count, 2)

    def test_stops_on_403_without_retry(self):
        with patch("statistics_module.data_preparation.sofascore_requests.requests.get", return_value=response(403)) as get, \
             patch("statistics_module.data_preparation.sofascore_requests.time.sleep") as sleep:
            with self.assertRaisesRegex(PermissionError, "--offline"):
                SofaScoreRequests(3, transport="requests").get("https://example.test/seasons")
        get.assert_called_once()
        sleep.assert_not_called()

    def test_reports_challenge_reason(self):
        denied = response(403)
        denied.json.return_value = {"error": {"reason": "challenge"}}
        with patch("statistics_module.data_preparation.sofascore_requests.requests.get", return_value=denied):
            with self.assertRaisesRegex(PermissionError, "reason: challenge"):
                SofaScoreRequests(0, transport="requests").get("https://example.test/seasons")

    def test_retries_503_only_up_to_limit(self):
        with patch("statistics_module.data_preparation.sofascore_requests.requests.get", return_value=response(503)) as get, \
             patch("statistics_module.data_preparation.sofascore_requests.time.sleep"):
            with self.assertRaisesRegex(RuntimeError, "503"):
                SofaScoreRequests(0, max_retries=2, transport="requests").get("https://example.test/seasons")
        self.assertEqual(get.call_count, 3)

    def test_http3_curl_encodes_params_and_returns_json(self):
        body = b'{"results": [{"player": {"id": 1}}]}'
        result = Mock(returncode=0, stdout=body + b"\n__SOFASCORE_STATUS__200\n__SOFASCORE_RETRY_AFTER__", stderr=b"")
        with patch("statistics_module.data_preparation.sofascore_requests.subprocess.run", return_value=result) as run:
            response = SofaScoreRequests(0).get(
                "https://example.test/statistics", params={"fields": "goals,rating", "limit": 1},
            )
        self.assertEqual(response.json()["results"][0]["player"]["id"], 1)
        command = run.call_args.args[0]
        self.assertIn("--http3-only", command)
        self.assertIn("fields=goals%2Crating", command[-1])
        self.assertIn("limit=1", command[-1])

    def test_http3_curl_uses_retry_after_header(self):
        result = Mock(returncode=0, stdout=b"{}\n__SOFASCORE_STATUS__429\n__SOFASCORE_RETRY_AFTER__8", stderr=b"")
        clock = [10.0]
        def sleep(seconds):
            clock[0] += seconds

        with patch("statistics_module.data_preparation.sofascore_requests.subprocess.run", return_value=result), \
             patch("statistics_module.data_preparation.sofascore_requests.time.monotonic", side_effect=lambda: clock[0]), \
             patch("statistics_module.data_preparation.sofascore_requests.time.sleep", side_effect=sleep) as pause:
            with self.assertRaisesRegex(requests.HTTPError, "429"):
                SofaScoreRequests(0, max_retries=1).get("https://example.test/seasons")
        pause.assert_called_once_with(8)


if __name__ == "__main__":
    unittest.main()
