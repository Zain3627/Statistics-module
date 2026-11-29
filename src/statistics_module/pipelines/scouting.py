"""Scouting data for one season: chosen players with traits, and player/team/league embeddings.

    .venv/bin/python -m statistics_module.pipelines.scouting               # build, save files, upload
    .venv/bin/python -m statistics_module.pipelines.scouting --no-upload   # build and save files only

Season and leagues come from [scouting] in config/competitions.toml (season = 26 means
2026/27). Run current_stats and squads (player positions) for those leagues first.

1. Read the season's domestic statistics of the scouting leagues and the players'
   positions from Supabase.
2. Build (src/statistics_module/scouting/): team and league profiles, the cohort (main
   club, known position, at least min_minutes), traits, and vectors from the frozen 2025
   v3 models in scouting/models/ (AE3 outfield, AE3b goalkeepers, T4 teams/leagues),
   centred per position.
3. Save data/processed/<season>/: scouting_players.csv, player_embeddings.csv,
   team_embeddings.csv, league_embeddings.csv (table-shaped, SofaScore ids) and
   cohort_report.csv (every domestic player and why he is in or out).
4. Upload in one transaction: the season's rows in scouting_players, player_embeddings,
   team_embeddings and league_embeddings are replaced.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from statistics_module.config import Config, load_config
from statistics_module.db import scouting as scouting_db
from statistics_module.scouting.build import SeasonBuild, build_season

logger = logging.getLogger(__name__)
FILES = ("scouting_players", "player_embeddings", "team_embeddings", "league_embeddings", "cohort_report")


def output_dir(data_dir: Path, season: int) -> Path:
    return data_dir / "processed" / str(season)


def save_build(build: SeasonBuild, directory: Path) -> dict[str, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    frames = {"scouting_players": build.players, "player_embeddings": build.player_vectors,
              "team_embeddings": build.team_vectors, "league_embeddings": build.league_vectors,
              "cohort_report": build.cohort_report}
    paths = {}
    for name, frame in frames.items():
        path = directory / f"{name}.csv"
        temporary = path.with_name(path.name + ".part")
        frame.to_csv(temporary, index=False)
        temporary.replace(path)
        paths[name] = path
    return paths


def run(connection, config: Config, upload: bool = True) -> dict:
    if config.scouting is None:
        raise SystemExit("No [scouting] section in config/competitions.toml.")
    scouting = config.scouting
    season = scouting.season
    label = f"{season}/{str(season + 1)[-2:]}"
    data = scouting_db.read_season(connection, season, list(scouting.leagues), list(config.settings.detailed_fields))
    if data.rows.empty:
        raise SystemExit(f"No {label} statistics for the scouting leagues in Supabase; run current_stats first.")
    if data.missing_leagues:
        logger.warning("No %s statistics for: %s (run current_stats --competitions ...)", label,
                       ", ".join(data.missing_leagues))
    finished = [slug for slug, active in data.active.items() if not active]
    if finished:
        logger.warning("%s is finished for %s; club matches are still taken from keeper/roster starts",
                       label, ", ".join(finished))
    excluded = {slug: set(names) for slug, names in config.excluded_clubs.get(season, {}).items()}
    logger.info("Building %s from %s rows (%s players with a position)", label, len(data.rows), len(data.positions))
    build = build_season(data.rows, data.positions, season, data.league_names, scouting.min_minutes, excluded)
    paths = save_build(build, output_dir(config.settings.data_dir, season))
    logger.info("Saved %s", paths["scouting_players"].parent)

    counts = None
    if upload:
        with connection.transaction():
            counts = scouting_db.replace_season(connection, season, build.players, build.player_vectors,
                                                build.team_vectors, build.league_vectors)
    report = build.cohort_report
    return {
        "season": season, "label": label, "directory": str(paths["scouting_players"].parent),
        "status": report.status.value_counts().to_dict(),
        "cohort": build.players.groupby(["competition", "position"]).size().unstack(fill_value=0),
        "missing_leagues": data.missing_leagues,
        "teams": len(build.team_vectors), "leagues": len(build.league_vectors),
        "upload": counts,
    }


def print_summary(summary: dict) -> None:
    print(f"\nScouting {summary['label']}: files in {summary['directory']}")
    print("Players by status: " + ", ".join(f"{k} {v}" for k, v in summary["status"].items()))
    print("\nCohort by league and position:")
    cohort = summary["cohort"]
    cohort["total"] = cohort.sum(axis=1)
    print(cohort.to_string())
    print(f"\nTeam vectors: {summary['teams']}, league vectors: {summary['leagues']}")
    if summary["missing_leagues"]:
        print("Leagues without statistics this season: " + ", ".join(summary["missing_leagues"]))
    if summary["upload"] is None:
        print("Not uploaded (--no-upload).")
    else:
        inserted, deleted = summary["upload"].inserted, summary["upload"].deleted
        print("Uploaded: " + ", ".join(f"{table} {inserted[table]} (replaced {deleted[table]})" for table in inserted))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m statistics_module.pipelines.scouting", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-upload", action="store_true", help="build and save the files, do not touch Supabase")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    pd.set_option("display.width", 160)
    config = load_config()

    from statistics_module.db import connect

    with connect(autocommit=True) as connection:
        summary = run(connection, config, upload=not args.no_upload)
    print_summary(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
