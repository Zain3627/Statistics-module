"""Fetch match heatmaps and summarize their touch coordinates by player.

Raw responses are cached as JSON so a run can be resumed without repeating
successful requests. Coordinates are SofaScore's 0-100 pitch coordinates;
the x-axis is left in source orientation, not asserted to be attack direction.
"""

from __future__ import annotations

import json
import logging
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

LOGGER = logging.getLogger(__name__)
BASE_URL = os.environ.get("SOFASCORE_API_BASE_URL", "https://api.sofascore.com/api/v1").rstrip("/")
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 Chrome/126.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.sofascore.com/",
    "X-Requested-With": "XMLHttpRequest",
}
SUMMARY_COLUMNS = [
    "heatmap_matches", "heatmap_points", "heatmap_mean_x", "heatmap_mean_y",
    "heatmap_std_x", "heatmap_std_y", "heatmap_defensive_third_share",
    "heatmap_middle_third_share", "heatmap_attacking_third_share",
    "heatmap_left_share", "heatmap_center_share", "heatmap_right_share",
    "heatmap_grid_entropy",
]


def summarize_heatmaps(points_by_event: dict[int, list[dict]]) -> dict[str, float | int]:
    """Summarize valid touch points across matches, weighting each touch equally."""
    coordinates = []
    matches = 0
    for points in points_by_event.values():
        valid = []
        for point in points:
            try:
                x, y = float(point["x"]), float(point["y"])
            except (KeyError, TypeError, ValueError):
                continue
            if np.isfinite(x) and np.isfinite(y) and 0 <= x <= 100 and 0 <= y <= 100:
                valid.append((x, y))
        if valid:
            matches += 1
            coordinates.extend(valid)
    result: dict[str, float | int] = {name: np.nan for name in SUMMARY_COLUMNS}
    result["heatmap_matches"] = matches
    result["heatmap_points"] = len(coordinates)
    if not coordinates:
        return result
    xy = np.asarray(coordinates, dtype=float)
    x, y = xy[:, 0], xy[:, 1]
    result.update({
        "heatmap_mean_x": float(x.mean()),
        "heatmap_mean_y": float(y.mean()),
        "heatmap_std_x": float(x.std()),
        "heatmap_std_y": float(y.std()),
        "heatmap_defensive_third_share": float((x < 100 / 3).mean()),
        "heatmap_middle_third_share": float(((x >= 100 / 3) & (x < 200 / 3)).mean()),
        "heatmap_attacking_third_share": float((x >= 200 / 3).mean()),
        "heatmap_left_share": float((y < 100 / 3).mean()),
        "heatmap_center_share": float(((y >= 100 / 3) & (y < 200 / 3)).mean()),
        "heatmap_right_share": float((y >= 200 / 3).mean()),
    })
    cells = np.histogram2d(x, y, bins=[np.linspace(0, 100, 4)] * 2)[0]
    probabilities = cells.ravel() / len(x)
    nonzero = probabilities[probabilities > 0]
    result["heatmap_grid_entropy"] = float(-(nonzero * np.log(nonzero)).sum() / np.log(9))
    return result


class HeatmapLoader:
    """Read player heatmap cache and fetch collector endpoints when enabled."""

    def __init__(self, cache_dir: Path, *, fetch: bool = False,
                 delay: float = 3.0, session: requests.Session | None = None,
                 transport: str | None = None) -> None:
        self.cache_dir = cache_dir
        self.fetch = fetch
        self.delay = delay
        self.transport = transport or ("requests" if session is not None else "curl-http3")
        if self.transport not in {"requests", "curl-http3"}:
            raise ValueError(f"Unknown SofaScore transport: {self.transport}")
        self.session = session or requests.Session()
        self.session.headers.update(HEADERS)

    def _request(self, endpoint: str) -> requests.Response:
        url = f"{BASE_URL}{endpoint}"
        if self.transport == "requests":
            return self.session.get(url, timeout=30)
        command = [
            "curl", "--http3-only", "--silent", "--show-error", "--compressed",
            "--connect-timeout", "10", "--max-time", "30",
            "--write-out", "\n__SOFASCORE_STATUS__%{http_code}",
        ]
        # The default curl User-Agent is accepted over HTTP/3 here; a copied
        # browser User-Agent has been observed to receive HTTP 403.
        command.append(url)
        try:
            result = subprocess.run(command, capture_output=True, timeout=35)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise requests.RequestException(f"HTTP/3 curl failed: {error}") from error
        marker = b"\n__SOFASCORE_STATUS__"
        if result.returncode != 0 or marker not in result.stdout:
            detail = result.stderr.decode("utf-8", errors="replace").strip()
            raise requests.RequestException(
                f"HTTP/3 curl failed (exit {result.returncode}): {detail}"
            )
        body, status = result.stdout.rsplit(marker, 1)
        response = requests.Response()
        response.status_code = int(status)
        response._content = body
        response.url = url
        return response

    def summarize_players(
        self, player_ids: pd.Series, event_ids: set[int] | None = None,
    ) -> pd.DataFrame:
        rows = []
        for player_id in player_ids.dropna().astype(int).unique():
            points_by_event = self._player_heatmaps(player_id, event_ids)
            rows.append({"player_id": player_id, **summarize_heatmaps(points_by_event)})
        return pd.DataFrame(rows, columns=["player_id", *SUMMARY_COLUMNS])

    def _player_heatmaps(
        self, player_id: int, event_ids_filter: set[int] | None = None,
    ) -> dict[int, list[dict]]:
        player_dir = self.cache_dir / str(player_id)
        event_ids: set[int] = set()
        if player_dir.is_dir():
            for path in player_dir.glob("event_*.json"):
                try:
                    event_id = int(path.stem.removeprefix("event_"))
                    if event_ids_filter is None or event_id in event_ids_filter:
                        event_ids.add(event_id)
                except ValueError:
                    continue
        result = {}
        for event_id in sorted(event_ids):
            payload = self._json(player_dir / f"event_{event_id}.json", "")
            if payload is not None and isinstance(payload.get("heatmap"), list):
                result[event_id] = payload["heatmap"]
        return result

    def _json(self, path: Path, endpoint: str) -> dict | None:
        if path.is_file():
            try:
                with path.open(encoding="utf-8") as source:
                    payload = json.load(source)
                return payload if isinstance(payload, dict) else None
            except (OSError, ValueError):
                LOGGER.warning("Invalid heatmap cache: %s", path)
        if not self.fetch:
            return None
        try:
            for attempt in range(3):
                response = self._request(endpoint)
                if response.status_code not in (429, 500, 502, 503, 504):
                    break
                if attempt == 2:
                    break
                retry_after = response.headers.get("Retry-After", "")
                try:
                    wait = min(120.0, max(0.0, float(retry_after)))
                except ValueError:
                    wait = min(120.0, 10.0 * 2**attempt)
                LOGGER.warning("HTTP %s for %s; retrying after %.1fs", response.status_code, endpoint, wait)
                time.sleep(wait)
            if response.status_code == 403:
                try:
                    reason = response.json().get("error", {}).get("reason")
                except (ValueError, TypeError, AttributeError):
                    reason = None
                detail = f"; reason: {reason}" if reason else ""
                raise PermissionError(
                    f"SofaScore denied {endpoint} (HTTP 403{detail}). "
                    "Completed matches are saved in the season manifest and fetched responses "
                    "remain cached. Retry collection when this connection is allowed again."
                )
            if response.status_code == 404:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("{}", encoding="utf-8")
                return {}
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                return None
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload), encoding="utf-8")
            return payload
        except (requests.RequestException, ValueError) as error:
            LOGGER.warning("Could not load %s: %s", endpoint, error)
            return None
        finally:
            if self.delay:
                time.sleep(self.delay + random.uniform(0, min(self.delay, 1.0)))
