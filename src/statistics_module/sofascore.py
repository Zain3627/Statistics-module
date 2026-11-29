"""SofaScore API client: paced requests, bounded retries, and the endpoints we use.

Requests go through `curl --http3-only` by default, which is the transport that
SofaScore accepts from this project (plain `requests` and browser User-Agents
have received HTTP 403).
"""

from __future__ import annotations

import logging
import math
import subprocess
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import requests

logger = logging.getLogger(__name__)

BASE_URL = "https://api.sofascore.com/api/v1"


class SofaScoreClient:
    def __init__(self, delay: float, max_retries: int = 3, transport: str = "curl-http3") -> None:
        if not math.isfinite(delay) or delay < 0:
            raise ValueError("request delay must be finite and nonnegative")
        if transport not in {"curl-http3", "requests"}:
            raise ValueError(f"Unknown SofaScore transport: {transport}")
        self.delay = delay
        self.max_retries = max_retries
        self.transport = transport
        self.next_request_at = 0.0

    # -- endpoints -----------------------------------------------------------

    def seasons(self, tournament_id: int) -> list[dict]:
        """All seasons SofaScore lists for a competition: [{"id", "name", "year"}, ...]."""
        return self.get_json(f"{BASE_URL}/unique-tournament/{tournament_id}/seasons").get("seasons", [])

    def team_players(self, team_id: int) -> list[dict]:
        """A club's current squad: the `player` objects of /team/{id}/players."""
        payload = self.get_json(f"{BASE_URL}/team/{team_id}/players")
        return [entry["player"] for entry in payload.get("players", []) if entry.get("player")]

    def statistics_page(self, tournament_id: int, season_id: int, fields: list[str],
                        offset: int, page_limit: int = 100) -> dict:
        """One page of players' season totals: {"results": [...], "page": n, "pages": total}."""
        return self.get_json(
            f"{BASE_URL}/unique-tournament/{tournament_id}/season/{season_id}/statistics",
            params={
                "limit": page_limit,
                "order": "-rating",
                "offset": offset,
                "accumulation": "total",
                "fields": ",".join(fields),
                "filters": "",
            },
        )

    def player_statistics(self, tournament_id: int, season_id: int, fields: list[str],
                          page_limit: int = 100) -> list[dict]:
        """Every player's season totals for one competition-season (all pages, no caching)."""
        rows: list[dict] = []
        offset = 0
        while True:
            payload = self.statistics_page(tournament_id, season_id, fields, offset, page_limit)
            rows.extend(payload.get("results", []))
            if is_last_page(payload):
                return rows
            offset += page_limit

    # -- transport -----------------------------------------------------------

    def get_json(self, url: str, params: dict | None = None) -> dict:
        return self.get(url, params=params).json()

    def get(self, url: str, params: dict | None = None) -> requests.Response:
        for attempt in range(self.max_retries + 1):
            wait = self.next_request_at - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            # The delay applies even when the request fails.
            self.next_request_at = time.monotonic() + self.delay
            try:
                response = self._request(url, params)
            except (requests.Timeout, requests.ConnectionError):
                if attempt == self.max_retries:
                    raise
                self.next_request_at = max(self.next_request_at, time.monotonic() + min(2 ** attempt, 30))
                logger.warning("SofaScore connection failed; retrying (%s/%s)", attempt + 1, self.max_retries)
                continue

            if response.status_code == 403:
                raise PermissionError(
                    f"SofaScore denied {url} (HTTP 403). This is an access restriction, not a rate "
                    "limit; slowing down will not help. Try again later or use existing raw files."
                )
            if response.status_code == 429 or 500 <= response.status_code < 600:
                if attempt == self.max_retries:
                    response.raise_for_status()
                retry_after = retry_after_seconds(response.headers.get("Retry-After"))
                delay = max(self.delay, min(2 ** attempt, 30), retry_after or 0)
                if delay > 120:
                    raise RuntimeError(f"SofaScore asked to wait {delay:.0f}s before retrying {url}; try later.")
                logger.warning("SofaScore HTTP %s; retrying in %.1fs (%s/%s)",
                               response.status_code, delay, attempt + 1, self.max_retries)
                self.next_request_at = max(self.next_request_at, time.monotonic() + delay)
                continue
            response.raise_for_status()
            return response
        raise AssertionError("unreachable")

    def _request(self, url: str, params: dict | None) -> requests.Response:
        if params:
            url = requests.Request("GET", url, params=params).prepare().url
        if self.transport == "requests":
            return requests.get(url, timeout=30)
        command = [
            "curl", "--http3-only", "--silent", "--show-error", "--compressed",
            "--connect-timeout", "10", "--max-time", "30",
            "--write-out", "\n__STATUS__%{http_code}\n__RETRY_AFTER__%{header{retry-after}}",
            url,
        ]
        try:
            result = subprocess.run(command, capture_output=True, timeout=35)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise requests.ConnectionError(f"HTTP/3 curl failed: {error}") from error
        status_marker, retry_marker = b"\n__STATUS__", b"\n__RETRY_AFTER__"
        if result.returncode or status_marker not in result.stdout or retry_marker not in result.stdout:
            detail = result.stderr.decode("utf-8", errors="replace").strip()
            raise requests.ConnectionError(f"HTTP/3 curl failed (exit {result.returncode}): {detail}")
        body, metadata = result.stdout.rsplit(status_marker, 1)
        status, retry_after = metadata.split(retry_marker, 1)
        response = requests.Response()
        response.status_code = int(status)
        response._content = body
        response.url = url
        if retry_after:
            response.headers["Retry-After"] = retry_after.decode("ascii", errors="replace").strip()
        return response


def retry_after_seconds(value: str | None) -> float | None:
    if not value:
        return None
    try:
        seconds = float(value)
        return max(0.0, seconds) if math.isfinite(seconds) else None
    except ValueError:
        try:
            moment = parsedate_to_datetime(value)
            if moment.tzinfo is None:
                moment = moment.replace(tzinfo=timezone.utc)
            return max(0.0, (moment - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None


def is_last_page(payload: dict) -> bool:
    return payload.get("page", 0) >= payload.get("pages", 0)


def season_start_year(label: str) -> int:
    """SofaScore season label -> start year: "25/26" -> 2025, "2025/2026" -> 2025, "2026" -> 2026."""
    first = str(label).split("/", 1)[0].strip()
    return int(f"20{first}") if len(first) == 2 else int(first)


def flatten_statistics_row(row: dict) -> dict:
    """One API result -> flat record: identity columns, then the statistics as returned."""
    player = row.get("player") or {}
    team = row.get("team") or {}
    flat = {
        "player_id": player.get("id"),
        "player_name": player.get("name"),
        "player_slug": player.get("slug"),
        "team_id": team.get("id"),
        "team_name": team.get("name"),
    }
    flat.update({key: value for key, value in row.items() if key not in {"player", "team"}})
    return flat
