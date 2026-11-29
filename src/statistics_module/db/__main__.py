"""Database commands.

    .venv/bin/python -m statistics_module.db reset          # show target and counts only
    .venv/bin/python -m statistics_module.db reset --yes    # drop everything in public + all auth users
    .venv/bin/python -m statistics_module.db create         # create the agreed schema (empty tables)
    .venv/bin/python -m statistics_module.db seed-competitions   # competitions + SofaScore ids from the TOML
    .venv/bin/python -m statistics_module.db remove-excluded-clubs [--yes]   # delete rows of [excluded_clubs]
    .venv/bin/python -m statistics_module.db migrate             # apply db/migrations/*.sql
    .venv/bin/python -m statistics_module.db clear-squads premier_league --season 2025 [--yes]
"""

from __future__ import annotations

import argparse
import sys

import psycopg

from statistics_module.db import SQL_DIR, database_url

COUNTS_SQL = """
select
  (select count(*) from pg_class c join pg_namespace n on n.oid = c.relnamespace
    where n.nspname = 'public' and c.relkind in ('r', 'p', 'f', 'v', 'm', 'S')
      and not exists (select 1 from pg_depend d where d.objid = c.oid and d.deptype = 'e')),
  (select count(*) from pg_proc p join pg_namespace n on n.oid = p.pronamespace
    where n.nspname = 'public'
      and not exists (select 1 from pg_depend d where d.objid = p.oid and d.deptype = 'e')),
  (select count(*) from auth.users)
"""


def counts(connection: psycopg.Connection) -> tuple[int, int, int]:
    return connection.execute(COUNTS_SQL).fetchone()


def describe(connection: psycopg.Connection) -> str:
    info = connection.info
    relations, functions, users = counts(connection)
    return (f"host={info.host} port={info.port} database={info.dbname} user={info.user}\n"
            f"public tables/views/sequences: {relations}, public functions: {functions}, auth users: {users}")


def reset(confirmed: bool) -> int:
    with psycopg.connect(database_url(), autocommit=True) as connection:
        print("Target:\n" + describe(connection))
        if not confirmed:
            print("\nNothing was changed. Re-run with --yes to drop every object in public "
                  "and delete all auth users. This cannot be undone.", file=sys.stderr)
            return 1
        # The script manages its own transaction (begin ... commit).
        connection.execute((SQL_DIR / "reset.sql").read_text(encoding="utf-8"))
        print("\nAfter reset:\n" + describe(connection))
    return 0


def create() -> int:
    """Create the agreed schema (db/schema.sql) on an empty public schema."""
    with psycopg.connect(database_url(), autocommit=True) as connection:
        print("Target:\n" + describe(connection))
        relations, functions, _ = counts(connection)
        if relations or functions:
            print("\npublic is not empty; nothing was changed. Run `reset --yes` first.", file=sys.stderr)
            return 1
        # The script manages its own transaction (begin ... commit).
        connection.execute((SQL_DIR / "schema.sql").read_text(encoding="utf-8"))
        tables = connection.execute(
            "select count(*) from pg_tables where schemaname = 'public'").fetchone()[0]
        print(f"\nCreated: {tables} tables.\n" + describe(connection))
    return 0


def seed() -> int:
    """Write the competitions of config/competitions.toml (with SofaScore ids) to the DB."""
    from statistics_module.config import load_config

    from statistics_module.db import seed_competitions

    competitions = load_config().historical.competitions
    with psycopg.connect(database_url()) as connection:
        inserted, updated = seed_competitions(connection, competitions)
        rows = connection.execute(
            "select slug, source_id, competition_type, coalesce(country, '-') from public.competitions order by id"
        ).fetchall()
    print(f"Competitions: {inserted} inserted, {updated} updated, {len(rows)} in the table.")
    for slug, source_id, kind, country in rows:
        print(f"  {slug:<26} source_id={source_id:<6} {kind:<17} {country}")
    return 0


def remove_excluded_clubs(confirmed: bool) -> int:
    """Delete statistics rows of clubs listed under [excluded_clubs] in the TOML."""
    from statistics_module.config import load_config

    from statistics_module.db.football import delete_stats_rows, find_excluded_club_rows

    excluded = load_config().excluded_clubs
    with psycopg.connect(database_url()) as connection:
        rows = find_excluded_club_rows(connection, excluded)
        print(f"{len(rows)} statistics rows of excluded clubs:")
        for _, _, _, player, team, slug, year in rows:
            print(f"  {year} {slug:<22} {team:<22} {player}")
        if not rows:
            return 0
        if not confirmed:
            print("\nNothing was changed. Re-run with --yes to delete these rows.", file=sys.stderr)
            return 1
        with connection.transaction():
            deleted = delete_stats_rows(connection, rows)
    print(f"Deleted {deleted} rows. Teams and players are kept.")
    return 0


def clear_squads_command(league: str, season: int | None, confirmed: bool) -> int:
    """Delete a league's squads (memberships of its clubs in that season, and players left orphaned)."""
    from statistics_module.config import load_config
    from statistics_module.db.squads import clear_squads, league_clubs

    config = load_config()
    season = season if season is not None else config.squads.season
    with psycopg.connect(database_url()) as connection:
        year, clubs = league_clubs(connection, league, season)
        if not clubs:
            print(f"{league} has no clubs with statistics for season {season} in the database.", file=sys.stderr)
            return 1
        ids = [source_id for source_id, _ in clubs]
        memberships, players = clear_squads(connection, ids, dry_run=True)
        print(f"{league} {year}/{str(year + 1)[-2:]}: {len(clubs)} clubs ({', '.join(name for _, name in clubs)})")
        print(f"Would delete {memberships} memberships and {players} players that only exist through them.")
        if not confirmed:
            print("\nNothing was changed. Re-run with --yes to delete.", file=sys.stderr)
            return 1
        with connection.transaction():
            memberships, players = clear_squads(connection, ids, dry_run=False)
    print(f"Deleted {memberships} memberships and {players} players. Teams and other player details are kept.")
    return 0


def migrate() -> int:
    """Apply db/migrations/*.sql in name order. Every migration is written to be safe to re-run."""
    files = sorted((SQL_DIR / "migrations").glob("*.sql"))
    with psycopg.connect(database_url()) as connection:
        with connection.transaction():
            for path in files:
                connection.execute(path.read_text(encoding="utf-8"))
                print(f"applied {path.name}")
    print(f"{len(files)} migrations applied.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m statistics_module.db", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    reset_parser = commands.add_parser("reset", help="drop all public objects and delete all auth users")
    reset_parser.add_argument("--yes", action="store_true", help="confirm the irreversible reset")
    commands.add_parser("create", help="create the agreed tables, view and function (public must be empty)")
    commands.add_parser("seed-competitions", help="write the competitions and their SofaScore ids from the TOML")
    remove_parser = commands.add_parser("remove-excluded-clubs",
                                        help="delete stats rows of clubs listed under [excluded_clubs]")
    remove_parser.add_argument("--yes", action="store_true", help="confirm the delete")
    commands.add_parser("migrate", help="apply db/migrations/*.sql (safe to re-run)")
    clear_parser = commands.add_parser("clear-squads", help="delete a league's squads (memberships + orphaned players)")
    clear_parser.add_argument("league", help="league slug, e.g. premier_league")
    clear_parser.add_argument("--season", type=int, help="start year of the clubs (default: [squads].season)")
    clear_parser.add_argument("--yes", action="store_true", help="confirm the delete")
    args = parser.parse_args(argv)
    if args.command == "migrate":
        return migrate()
    if args.command == "clear-squads":
        return clear_squads_command(args.league, args.season, args.yes)
    if args.command == "remove-excluded-clubs":
        return remove_excluded_clubs(args.yes)
    if args.command == "reset":
        return reset(args.yes)
    if args.command == "create":
        return create()
    if args.command == "seed-competitions":
        return seed()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
