"""Current-season player statistics: the season being played, for the historical competitions.

    .venv/bin/python -m statistics_module.pipelines.current_stats
    .venv/bin/python -m statistics_module.pipelines.current_stats --competitions premier_league
    .venv/bin/python -m statistics_module.pipelines.current_stats --fresh   # discard an unfinished run

The season is the one after the last finished season (2026 = 2026/27 until July 2027).
For every competition in [historical] of config/competitions.toml:

1. Look up the season's SofaScore id (season list cached on disk, refreshed when
   the new season is missing). Competitions whose season has not started on
   SofaScore are reported and skipped.
2. Download every page, saving each one in data/cache/current/<year>/<slug>/.
3. Save data/raw/<year>/<competition>.csv (overwritten on every run).
4. In one transaction: upsert the competition_season (is_active = true) and replace
   its statistics with this snapshot; new teams and players are added.

Resuming: progress is kept in data/cache/current/<year>/state.json. Re-running after
an interruption skips competitions already uploaded in that run and reuses the saved
pages of the one that was interrupted. A run or pages older than 12 hours are not
resumed (downloaded again) so one file never mixes matchweeks. When every requested
competition is done, the run's cache is deleted and the next run starts fresh.

A competition-season set to is_active = false in Supabase (season over) is left alone;
it belongs to historical_stats from then on.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from statistics_module.config import Config, last_finished_start_year, load_config
from statistics_module.db import football
from statistics_module.sofascore import SofaScoreClient

from statistics_module.pipelines.historical_stats import check_slugs
from statistics_module.pipelines.stats_common import (
    Outcome, PageCache, SeasonLookup, download_statistics, drop_excluded_clubs, page_cache_dir,
    print_summary, raw_stats_path, save_statistics, write_atomic,
)

logger = logging.getLogger(__name__)
PIPELINE = "current"
PAGE_MAX_AGE_SECONDS = 12 * 3600


def current_start_year() -> int:
    return last_finished_start_year() + 1


@dataclass
class RunState:
    """Which competitions this run has already uploaded (data/cache/current/<year>/state.json)."""

    path: Path
    started_at: str
    loaded: list[str] = field(default_factory=list)

    @classmethod
    def open(cls, run_dir: Path, fresh: bool, max_age_seconds: float = PAGE_MAX_AGE_SECONDS) -> tuple["RunState", bool]:
        path = run_dir / "state.json"
        if fresh and run_dir.exists():
            shutil.rmtree(run_dir)
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            started = datetime.fromisoformat(data["started_at"])
            age = (datetime.now(timezone.utc) - started).total_seconds()
            if age <= max_age_seconds:
                return cls(path, data["started_at"], list(data.get("loaded", []))), True
            logger.info("Unfinished run from %s is %.1f h old; starting a new run", data["started_at"], age / 3600)
        if run_dir.exists():  # pages without a state file: leftovers, start clean
            shutil.rmtree(run_dir)
        state = cls(path, datetime.now(timezone.utc).isoformat(timespec="seconds"))
        state.save()
        return state, False

    def mark_loaded(self, slug: str) -> None:
        if slug not in self.loaded:
            self.loaded.append(slug)
        self.save()

    def save(self) -> None:
        write_atomic(self.path, json.dumps({"started_at": self.started_at, "loaded": self.loaded}, indent=1))


def run(connection, config: Config, year: int, slugs: list[str] | None = None, fresh: bool = False,
        client_factory=None) -> list[Outcome]:
    if year <= last_finished_start_year():
        raise SystemExit(f"{year} is a finished season; use historical_stats.")
    settings = config.settings
    competitions = [c for c in config.historical.competitions if slugs is None or c.slug in slugs]
    in_db = football.competitions_by_slug(connection, [c.slug for c in competitions])
    missing = [c.slug for c in competitions if c.slug not in in_db]
    if missing:
        raise SystemExit(f"Not in the competitions table: {', '.join(missing)}. "
                         "Run `python -m statistics_module.db seed-competitions` first.")

    run_dir = settings.data_dir / "cache" / PIPELINE / str(year)
    state, resumed = RunState.open(run_dir, fresh)
    if resumed:
        logger.info("Resuming the run started %s (%s competitions already uploaded)",
                    state.started_at, len(state.loaded))
    captured_at = datetime.fromisoformat(state.started_at)
    client_factory = client_factory or (lambda: SofaScoreClient(settings.request_delay_seconds))
    lookup = SeasonLookup(settings.data_dir, client_factory)
    outcomes: list[Outcome] = []

    for competition in competitions:
        slug = competition.slug
        if slug in state.loaded:
            outcomes.append(Outcome(slug, year, "already uploaded in this run"))
            continue
        db_competition = in_db[slug]
        if football.competition_season_state(connection, db_competition.id, year) is False:
            outcomes.append(Outcome(slug, year, "season closed (is_active = false)"))
            state.mark_loaded(slug)
            continue
        season = lookup.get(competition, db_competition.source_id, [year]).get(year)
        if season is None:
            outcomes.append(Outcome(slug, year, "season not on SofaScore yet"))
            state.mark_loaded(slug)
            continue
        label = f"{slug} {season['label']}"
        logger.info("Downloading %s (season id %s)", label, season["id"])
        cache = PageCache(page_cache_dir(settings.data_dir, PIPELINE, year, slug))
        rows = download_statistics(lookup.client(), db_competition.source_id, season["id"],
                                   list(settings.detailed_fields), settings.page_limit, cache,
                                   max_age_seconds=PAGE_MAX_AGE_SECONDS, label=label)
        if not rows:
            outcomes.append(Outcome(slug, year, "no statistics yet"))
            state.mark_loaded(slug)
            continue
        frame = save_statistics(rows, raw_stats_path(settings.data_dir, year, slug))
        frame = drop_excluded_clubs(frame, config, year, slug)
        with connection.transaction():
            season_id = football.upsert_competition_season(
                connection, db_competition.id, season["id"], year, season["label"], is_active=True)
            counts, deleted = football.replace_competition_season_stats(connection, season_id, frame, captured_at)
        state.mark_loaded(slug)
        outcomes.append(Outcome(slug, year, "downloaded and uploaded", counts.rows, counts.new_teams,
                                counts.new_players))
        logger.info("%s: %s rows (%s stale rows removed; %s new teams, %s new players)", label, counts.rows, deleted,
                    counts.new_teams, counts.new_players)

    if set(state.loaded) >= {c.slug for c in competitions}:
        shutil.rmtree(run_dir, ignore_errors=True)  # every requested competition done; next run starts fresh
    return outcomes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m statistics_module.pipelines.current_stats",
                                     description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--competitions", nargs="+", metavar="SLUG", help="only these competition slugs")
    parser.add_argument("--fresh", action="store_true", help="discard an unfinished run and start over")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    config = load_config()
    check_slugs(config, args.competitions)
    year = current_start_year()
    logger.info("Season: %s/%s", year, str(year + 1)[-2:])

    from statistics_module.db import connect

    with connect(autocommit=True) as connection:
        outcomes = run(connection, config, year, args.competitions, args.fresh)
    print_summary(outcomes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
