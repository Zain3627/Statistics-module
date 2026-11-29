"""Historical player statistics: finished seasons of the historical competitions.

    .venv/bin/python -m statistics_module.pipelines.historical_stats
    .venv/bin/python -m statistics_module.pipelines.historical_stats --years 2022 2023 --competitions la_liga
    .venv/bin/python -m statistics_module.pipelines.historical_stats --offline   # never call SofaScore

For every competition in [historical] of config/competitions.toml and every
finished season from first_year on:

1. Skip it if Supabase already has statistics for that competition-season
   (no SofaScore call).
2. Look up the SofaScore season id from the competition's season list
   (competitions.source_id from Supabase; the list is cached on disk).
3. Use data/raw/<year>/<competition>.csv if it exists; otherwise download the
   statistics page by page (each page checkpointed in data/cache/historical/),
   clean them and save that file.
4. In one transaction: upsert the competition_season (is_active = false), add
   new teams and players (name and slug only), and insert or update the
   statistics rows.

Interrupted? Run the same command again: loaded seasons are skipped, saved files
are reused, and a half-downloaded season continues from its last saved page.

Requires `python -m statistics_module.db seed-competitions` first.
Player details and squads (player_team_memberships) are not loaded here.
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone

import pandas as pd

from statistics_module.config import Config, last_finished_start_year, load_config
from statistics_module.db import football
from statistics_module.sofascore import SofaScoreClient

from statistics_module.pipelines.stats_common import (
    Outcome, PageCache, SeasonLookup, download_statistics, drop_excluded_clubs, page_cache_dir,
    print_summary, raw_stats_path, save_statistics,
)

logger = logging.getLogger(__name__)
PIPELINE = "historical"


def run(connection, config: Config, years: list[int], slugs: list[str] | None = None,
        offline: bool = False, client_factory=None) -> list[Outcome]:
    settings = config.settings
    competitions = [c for c in config.historical.competitions if slugs is None or c.slug in slugs]
    in_db = football.competitions_by_slug(connection, [c.slug for c in competitions])
    missing = [c.slug for c in competitions if c.slug not in in_db]
    if missing:
        raise SystemExit(f"Not in the competitions table: {', '.join(missing)}. "
                         "Run `python -m statistics_module.db seed-competitions` first.")
    client_factory = client_factory or (lambda: SofaScoreClient(settings.request_delay_seconds))
    lookup = SeasonLookup(settings.data_dir, client_factory, offline)
    loaded = football.loaded_competition_seasons(connection)
    outcomes: list[Outcome] = []

    for competition in competitions:
        db_competition = in_db[competition.slug]
        needed = [year for year in years if (db_competition.id, year) not in loaded]
        outcomes += [Outcome(competition.slug, year, "already in database")
                     for year in years if year not in needed]
        if not needed:
            continue
        seasons = lookup.get(competition, db_competition.source_id, needed)
        for year in needed:
            season = seasons.get(year)
            if season is None:
                status = "season id unknown (offline, no cache)" if offline and not seasons else "no SofaScore season"
                outcomes.append(Outcome(competition.slug, year, status))
                continue
            path = raw_stats_path(settings.data_dir, year, competition.slug)
            if path.is_file():
                frame, source = pd.read_csv(path), "loaded from file"
            elif offline:
                outcomes.append(Outcome(competition.slug, year, "no file (offline)"))
                continue
            else:
                label = f"{competition.slug} {season['label']}"
                logger.info("Downloading %s (season id %s)", label, season["id"])
                cache = PageCache(page_cache_dir(settings.data_dir, PIPELINE, year, competition.slug))
                rows = download_statistics(lookup.client(), db_competition.source_id, season["id"],
                                           list(settings.detailed_fields), settings.page_limit, cache, label=label)
                if not rows:
                    cache.clear()
                    outcomes.append(Outcome(competition.slug, year, "SofaScore returned no statistics"))
                    continue
                frame, source = save_statistics(rows, path), "downloaded and loaded"
                cache.clear()  # the saved file is now the checkpoint
            frame = drop_excluded_clubs(frame, config, year, competition.slug)
            captured_at = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
            with connection.transaction():
                season_id = football.upsert_competition_season(
                    connection, db_competition.id, season["id"], year, season["label"], is_active=False)
                counts = football.load_competition_season_stats(connection, season_id, frame, captured_at)
            outcomes.append(Outcome(competition.slug, year, source, counts.rows, counts.new_teams, counts.new_players))
            logger.info("%s %s: %s rows (%s new teams, %s new players)", competition.slug, year,
                        counts.rows, counts.new_teams, counts.new_players)
    return outcomes


def target_years(config: Config, requested: list[int] | None) -> list[int]:
    last = last_finished_start_year()
    years = requested or list(range(config.historical.first_year, last + 1))
    unfinished = [year for year in years if year > last]
    if unfinished:
        raise SystemExit(f"Seasons starting in {unfinished} are not finished yet (last finished: {last}). "
                         "Use current_stats for the season being played.")
    return sorted(set(years))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m statistics_module.pipelines.historical_stats",
                                     description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--years", type=int, nargs="+", help="start years (default: first_year .. last finished)")
    parser.add_argument("--competitions", nargs="+", metavar="SLUG", help="only these competition slugs")
    parser.add_argument("--offline", action="store_true", help="never call SofaScore; use files and cache only")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    config = load_config()
    years = target_years(config, args.years)
    check_slugs(config, args.competitions)
    logger.info("Years: %s", years)

    from statistics_module.db import connect

    # autocommit: each competition-season's `with connection.transaction()` commits on its own,
    # so an interrupted run keeps what it already loaded and resumes from there.
    with connect(autocommit=True) as connection:
        outcomes = run(connection, config, years, args.competitions, args.offline)
    print_summary(outcomes)
    return 0


def check_slugs(config: Config, slugs: list[str] | None) -> None:
    if slugs:
        unknown = set(slugs) - {c.slug for c in config.historical.competitions}
        if unknown:
            raise SystemExit(f"Unknown competition slugs: {sorted(unknown)}")


if __name__ == "__main__":
    sys.exit(main())
