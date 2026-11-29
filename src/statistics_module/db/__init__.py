"""Supabase/Postgres helpers: connection settings and the reset command."""

from __future__ import annotations

import os
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[3]
SQL_DIR = MODULE_ROOT / "db"
ENV_FILE = MODULE_ROOT / ".env"


def read_env_file(path: Path) -> dict[str, str]:
    """Parse KEY=VALUE lines; blank lines and # comments are ignored, surrounding quotes stripped."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        values[key] = value
    return values


def database_url(env_file: Path = ENV_FILE) -> str:
    """DATABASE_URL from the environment, else from statistics-module/.env."""
    url = os.environ.get("DATABASE_URL") or read_env_file(env_file).get("DATABASE_URL")
    if not url:
        raise SystemExit(
            "DATABASE_URL is not set. Add it to statistics-module/.env "
            "(Supabase dashboard -> Connect -> Session pooler connection string)."
        )
    credentials = url.split("://", 1)[-1].rsplit("@", 1)[0]
    password = credentials.split(":", 1)[1] if ":" in credentials else ""
    if password.startswith("[") and password.endswith("]"):
        raise SystemExit(
            "DATABASE_URL: remove the square brackets around the password. Supabase's "
            "template shows [YOUR-PASSWORD]; the brackets are not part of the password."
        )
    return url


def connect(**kwargs):
    """Open a psycopg connection to DATABASE_URL."""
    import psycopg

    return psycopg.connect(database_url(), **kwargs)


SEED_COMPETITIONS_SQL = """
insert into public.competitions (slug, name, competition_type, country, source_id)
values (%(slug)s, %(name)s, %(type)s, %(country)s, %(tournament_id)s)
on conflict (source_id) do update
   set slug = excluded.slug,
       name = excluded.name,
       competition_type = excluded.competition_type,
       country = excluded.country
returning id, (xmax = 0) as inserted
"""


def seed_competitions(connection, competitions) -> tuple[int, int]:
    """Insert or update competitions (keyed by SofaScore id). Returns (inserted, updated)."""
    inserted = updated = 0
    with connection.transaction():
        for competition in competitions:
            row = connection.execute(SEED_COMPETITIONS_SQL, {
                "slug": competition.slug, "name": competition.name, "type": competition.type,
                "country": competition.country, "tournament_id": competition.tournament_id,
            }).fetchone()
            if row[1]:
                inserted += 1
            else:
                updated += 1
    return inserted, updated
