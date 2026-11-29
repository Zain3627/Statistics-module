"""Shared pieces of the statistics pipelines (historical_stats, current_stats).

Checkpoints, so an interrupted run resumes instead of starting over:
- season lists: data/raw/sofascore_seasons/<slug>.json
- statistics pages: data/cache/<pipeline>/<year>/<slug>/page_<offset>.json (one per request)
- per competition-season files: data/raw/<year>/<slug>.csv
- uploads: one committed transaction per competition-season
Every file is written to `<name>.part` first and then renamed, so a checkpoint is
either complete or absent.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from statistics_module.config import Competition, Config
from statistics_module.sofascore import flatten_statistics_row, is_last_page, season_start_year

logger = logging.getLogger(__name__)


# -- paths -------------------------------------------------------------------------

def raw_stats_path(data_dir: Path, year: int, slug: str) -> Path:
    return data_dir / "raw" / str(year) / f"{slug}.csv"


def seasons_cache_path(data_dir: Path, slug: str) -> Path:
    return data_dir / "raw" / "sofascore_seasons" / f"{slug}.json"


def page_cache_dir(data_dir: Path, pipeline: str, year: int, slug: str) -> Path:
    return data_dir / "cache" / pipeline / str(year) / slug


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


# -- page checkpoints --------------------------------------------------------------

class PageCache:
    """One JSON file per downloaded statistics page."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def path(self, offset: int) -> Path:
        return self.directory / f"page_{offset:06d}.json"

    def get(self, offset: int) -> dict | None:
        path = self.path(offset)
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:  # should not happen with atomic writes; refetch if it does
            path.unlink()
            return None

    def put(self, offset: int, payload: dict) -> None:
        write_atomic(self.path(offset), json.dumps(payload, ensure_ascii=False))

    def pages(self) -> list[Path]:
        return sorted(self.directory.glob("page_*.json")) if self.directory.is_dir() else []

    def age_seconds(self) -> float | None:
        """Age of the oldest cached page, or None when the cache is empty."""
        pages = self.pages()
        return time.time() - min(p.stat().st_mtime for p in pages) if pages else None

    def clear(self) -> None:
        if self.directory.exists():
            shutil.rmtree(self.directory)


def download_statistics(client, tournament_id: int, season_id: int, fields: list[str], page_limit: int,
                        cache: PageCache, max_age_seconds: float | None = None, label: str = "") -> list[dict]:
    """All pages of a competition-season, reusing cached pages and saving each new one.

    With max_age_seconds, a cache whose oldest page is older is discarded first, so one
    file never mixes data from different days of a season in progress.
    """
    age = cache.age_seconds()
    if max_age_seconds is not None and age is not None and age > max_age_seconds:
        logger.info("%s: cached pages are %.1f h old; downloading again", label, age / 3600)
        cache.clear()
    rows: list[dict] = []
    offset = reused = fetched = 0
    while True:
        payload = cache.get(offset)
        if payload is None:
            payload = client.statistics_page(tournament_id, season_id, fields, offset, page_limit)
            cache.put(offset, payload)
            fetched += 1
        else:
            reused += 1
        rows.extend(payload.get("results", []))
        if is_last_page(payload):
            break
        offset += page_limit
    if reused:
        logger.info("%s: %s cached pages reused, %s downloaded", label, reused, fetched)
    return dedupe_rows(rows)


def dedupe_rows(rows: list[dict]) -> list[dict]:
    """Keep the first row per (player, team): pages of a live table can overlap."""
    seen, unique = set(), []
    for row in rows:
        key = ((row.get("player") or {}).get("id"), (row.get("team") or {}).get("id"))
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return unique


# -- files -------------------------------------------------------------------------

def clean_statistics(frame: pd.DataFrame) -> pd.DataFrame:
    """Columns whose values are all whole numbers become integers (61000000.0 -> 61000000)."""
    frame = frame.copy()
    for column in frame.columns:
        values = frame[column]
        if values.dtype.kind != "f":
            continue
        present = values.dropna()
        if len(present) and (present == present.round()).all():
            frame[column] = values.astype("Int64")
    return frame


def save_statistics(rows: list[dict], path: Path) -> pd.DataFrame:
    frame = clean_statistics(pd.DataFrame(flatten_statistics_row(row) for row in rows))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)
    return frame


def drop_excluded_clubs(frame: pd.DataFrame, config: Config, year: int, slug: str) -> pd.DataFrame:
    names = config.excluded_clubs.get(year, {}).get(slug)
    if not names or "team_name" not in frame:
        return frame
    keep = ~frame["team_name"].isin(names)
    if (~keep).any():
        logger.info("%s %s: skipped %s rows of excluded clubs %s", slug, year, int((~keep).sum()), sorted(names))
    return frame[keep]


# -- SofaScore seasons -------------------------------------------------------------

def seasons_by_start_year(seasons: list[dict]) -> dict[int, dict]:
    """First listed (most recent) season for each start year."""
    by_year: dict[int, dict] = {}
    for season in seasons:
        try:
            year = season_start_year(season["year"])
        except (KeyError, ValueError):
            continue
        by_year.setdefault(year, {"id": int(season["id"]), "label": str(season["year"])})
    return by_year


class SeasonLookup:
    """SofaScore season ids per competition, cached in data/raw/sofascore_seasons/."""

    def __init__(self, data_dir: Path, client_factory, offline: bool = False) -> None:
        self.data_dir = data_dir
        self.client_factory = client_factory
        self.offline = offline
        self._client = None

    def get(self, competition: Competition, source_id: int, years: list[int]) -> dict[int, dict]:
        path = seasons_cache_path(self.data_dir, competition.slug)
        cached = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        if cached is not None:
            seasons = seasons_by_start_year(cached)
            if self.offline or all(year in seasons for year in years):
                return seasons
        if self.offline:
            return {}
        listed = self.client().seasons(source_id)
        write_atomic(path, json.dumps(listed, ensure_ascii=False, indent=1))
        return seasons_by_start_year(listed)

    def client(self):
        if self._client is None:
            self._client = self.client_factory()
        return self._client


# -- reporting ---------------------------------------------------------------------

@dataclass
class Outcome:
    competition: str
    year: int
    status: str
    rows: int = 0
    new_teams: int = 0
    new_players: int = 0


def print_summary(outcomes: list[Outcome]) -> None:
    print(f"\n{'competition':<26} {'year':<5} {'status':<40} {'rows':>6} {'new teams':>9} {'new players':>11}")
    for o in outcomes:
        print(f"{o.competition:<26} {o.year:<5} {o.status:<40} {o.rows:>6} {o.new_teams:>9} {o.new_players:>11}")
    print(f"\nTotal: {sum(o.rows for o in outcomes)} statistics rows written, "
          f"{sum(o.new_teams for o in outcomes)} new teams, {sum(o.new_players for o in outcomes)} new players.")
