"""Paced SofaScore requests with bounded retries for temporary failures."""

from __future__ import annotations

import logging
import math
import subprocess
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import requests

logger = logging.getLogger(__name__)


class SofaScoreRequests:
    """Space all requests, including season lookups, and respect rate limits."""

    def __init__(self, delay: float, max_retries: int = 3,
                 transport: str = "curl-http3") -> None:
        if not math.isfinite(delay) or delay < 0:
            raise ValueError("request_delay_seconds must be finite and nonnegative")
        if transport not in {"curl-http3", "requests"}:
            raise ValueError(f"Unknown SofaScore transport: {transport}")
        self.delay = delay
        self.max_retries = max_retries
        self.transport = transport
        self.next_request_at = 0.0

    def _request(self, url: str, **kwargs) -> requests.Response:
        if self.transport == "requests":
            return requests.get(url, timeout=30, **kwargs)

        # Match the working HTTP/3 transport used by the heatmap collector.
        # Do not send the copied browser User-Agent: it has received HTTP 403.
        params = kwargs.get("params")
        if params:
            url = requests.Request("GET", url, params=params).prepare().url
        command = [
            "curl", "--http3-only", "--silent", "--show-error", "--compressed",
            "--connect-timeout", "10", "--max-time", "30",
            "--write-out", "\n__SOFASCORE_STATUS__%{http_code}\n__SOFASCORE_RETRY_AFTER__%{header{retry-after}}",
            url,
        ]
        try:
            result = subprocess.run(command, capture_output=True, timeout=35)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise requests.ConnectionError(f"HTTP/3 curl failed: {error}") from error
        marker = b"\n__SOFASCORE_STATUS__"
        retry_marker = b"\n__SOFASCORE_RETRY_AFTER__"
        if result.returncode or marker not in result.stdout or retry_marker not in result.stdout:
            detail = result.stderr.decode("utf-8", errors="replace").strip()
            raise requests.ConnectionError(
                f"HTTP/3 curl failed (exit {result.returncode}): {detail}"
            )
        body, metadata = result.stdout.rsplit(marker, 1)
        status, retry_after = metadata.split(retry_marker, 1)
        response = requests.Response()
        response.status_code = int(status)
        response._content = body
        response.url = url
        if retry_after:
            response.headers["Retry-After"] = retry_after.decode("ascii", errors="replace").strip()
        return response

    def get(self, url: str, **kwargs) -> requests.Response:
        for attempt in range(self.max_retries + 1):
            wait = self.next_request_at - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            # Apply the delay even if this request fails or times out.
            self.next_request_at = time.monotonic() + self.delay
            try:
                response = self._request(url, **kwargs)
            except (requests.Timeout, requests.ConnectionError):
                if attempt == self.max_retries:
                    raise
                self.next_request_at = max(
                    self.next_request_at, time.monotonic() + min(2 ** attempt, 30)
                )
                logger.warning("SofaScore connection failed; retrying request (%s/%s)", attempt + 1, self.max_retries)
                continue

            if response.status_code == 403:
                try:
                    reason = response.json().get("error", {}).get("reason")
                except (ValueError, TypeError, AttributeError):
                    reason = None
                detail = f"; reason: {reason}" if reason else ""
                raise PermissionError(
                    f"SofaScore denied {url} (HTTP 403{detail}). This can be an access restriction, "
                    "not a rate limit; slowing requests cannot guarantee access. "
                    "Use --offline to rebuild from existing CSVs."
                )
            if response.status_code == 429 or 500 <= response.status_code < 600:
                if attempt == self.max_retries:
                    response.raise_for_status()
                retry_after = _retry_after_seconds(response.headers.get("Retry-After"))
                backoff = min(2 ** attempt, 30)
                delay = max(self.delay, backoff, retry_after or 0)
                if delay > 120:
                    raise RuntimeError(
                        f"SofaScore asked to wait {delay:.0f}s before retrying {url}; "
                        "stop now and try again later."
                    )
                logger.warning("SofaScore HTTP %s; retrying in %.1fs (%s/%s)",
                               response.status_code, delay, attempt + 1, self.max_retries)
                self.next_request_at = max(self.next_request_at, time.monotonic() + delay)
                continue
            response.raise_for_status()
            return response

        raise AssertionError("unreachable")


def _retry_after_seconds(value: str | None) -> float | None:
    if not value:
        return None
    try:
        seconds = float(value)
        return max(0.0, seconds) if math.isfinite(seconds) else None
    except ValueError:
        try:
            date = parsedate_to_datetime(value)
            if date.tzinfo is None:
                date = date.replace(tzinfo=timezone.utc)
            return max(0.0, (date - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None
