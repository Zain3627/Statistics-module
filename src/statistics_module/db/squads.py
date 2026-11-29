"""Write current squads into teams, players and player_team_memberships.

Every function runs inside the caller's transaction.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from statistics_module.db.football import _value

TEAM_COLUMNS = ["source_id", "name", "slug", "short_name", "name_code", "country"]
PLAYER_COLUMNS = ["source_id", "name", "slug", "short_name", "first_name", "last_name",
                  "date_of_birth", "height_cm", "preferred_foot", "country", "position"]
MEMBERSHIP_COLUMNS = ["player_source_id", "team_source_id", "jersey_number", "market_value",
                      "contract_until", "captured_at"]


@dataclass(frozen=True)
class SquadCounts:
    teams_updated: int
    players_inserted: int
    players_updated: int
    memberships_removed: int
    memberships_written: int


def league_clubs(connection, league_slug: str, season: int | None = None) -> tuple[int | None, list[tuple[int, str]]]:
    """(start_year, [(club source_id, name)]) of the clubs with statistics in that league's season.

    season is a start year (2026 = 2026/27); None means the latest season with statistics.
    """
    rows = connection.execute(
        """with latest as (
               select cs.id, cs.start_year
                 from public.competition_seasons cs
                 join public.competitions c on c.id = cs.competition_id
                where c.slug = %s
                  and (%s::smallint is null or cs.start_year = %s::smallint)
                  and exists (select 1 from public.player_competition_season_stats s
                               where s.competition_season_id = cs.id)
                order by cs.start_year desc
                limit 1)
           select distinct latest.start_year, t.source_id, t.name
             from latest
             join public.player_competition_season_stats s on s.competition_season_id = latest.id
             join public.teams t on t.id = s.team_id
            order by t.name""",
        [league_slug, season, season],
    ).fetchall()
    if not rows:
        return None, []
    return int(rows[0][0]), [(source_id, name) for _, source_id, name in rows]


ORPHAN_PLAYERS_WHERE = """
    not exists (select 1 from public.player_competition_season_stats s where s.player_id = p.id)
    and not exists (select 1 from public.player_team_memberships m where m.player_id = p.id)
    and not exists (select 1 from public.scouting_players sp where sp.player_id = p.id)
    and not exists (select 1 from public.player_embeddings pe where pe.player_id = p.id)"""


def clear_squads(connection, team_source_ids: list[int], dry_run: bool) -> tuple[int, int]:
    """Delete these clubs' memberships, then players left with no stats, membership or scouting row.

    Returns (memberships, players) deleted, or that would be deleted when dry_run.
    Player details of players that remain are kept.
    """
    if dry_run:
        memberships = connection.execute(
            """select count(*) from public.player_team_memberships m join public.teams t on t.id = m.team_id
                where t.source_id = any(%s)""", [team_source_ids]).fetchone()[0]
        players = connection.execute(
            f"""select count(*) from public.players p
                 where not exists (select 1 from public.player_competition_season_stats s where s.player_id = p.id)
                   and not exists (select 1 from public.player_team_memberships m
                                     join public.teams t on t.id = m.team_id
                                    where m.player_id = p.id and not (t.source_id = any(%s)))
                   and not exists (select 1 from public.scouting_players sp where sp.player_id = p.id)
                   and not exists (select 1 from public.player_embeddings pe where pe.player_id = p.id)""",
            [team_source_ids]).fetchone()[0]
        return memberships, players
    memberships = connection.execute(
        """delete from public.player_team_memberships m using public.teams t
            where t.id = m.team_id and t.source_id = any(%s)""", [team_source_ids]).rowcount
    players = connection.execute(f"delete from public.players p where {ORPHAN_PLAYERS_WHERE}").rowcount
    return memberships, players


def _copy(connection, table: str, columns: list[str], frame: pd.DataFrame) -> None:
    with connection.cursor() as cursor:
        with cursor.copy(f"copy {table} ({', '.join(columns)}) from stdin") as copy:
            for record in frame[columns].itertuples(index=False):
                copy.write_row([_value(value) for value in record])


def upload_squads(connection, teams: pd.DataFrame, players: pd.DataFrame,
                  memberships: pd.DataFrame) -> SquadCounts:
    """Update club metadata, upsert player details, replace the league clubs' memberships."""
    connection.execute("""create temp table stage_teams (source_id bigint, name text, slug text, short_name text,
                            name_code text, country text) on commit drop""")
    connection.execute("""create temp table stage_players (source_id bigint, name text, slug text, short_name text,
                            first_name text, last_name text, date_of_birth date, height_cm smallint,
                            preferred_foot text, country text, position char(1)) on commit drop""")
    connection.execute("""create temp table stage_memberships (player_source_id bigint, team_source_id bigint,
                            jersey_number smallint, market_value numeric(14, 2), contract_until date,
                            captured_at timestamptz) on commit drop""")
    _copy(connection, "stage_teams", TEAM_COLUMNS, teams)
    _copy(connection, "stage_players", PLAYER_COLUMNS, players)
    _copy(connection, "stage_memberships", MEMBERSHIP_COLUMNS, memberships)

    teams_updated = connection.execute(
        """insert into public.teams (source_id, name, slug, short_name, name_code, country)
           select source_id, name, slug, short_name, name_code, country from stage_teams
           on conflict (source_id) do update
              set slug = coalesce(excluded.slug, teams.slug),
                  short_name = coalesce(excluded.short_name, teams.short_name),
                  name_code = coalesce(excluded.name_code, teams.name_code),
                  country = coalesce(excluded.country, teams.country)"""
    ).rowcount
    result = connection.execute(
        """insert into public.players (source_id, name, slug, short_name, first_name, last_name,
                                       date_of_birth, height_cm, preferred_foot, country, position)
           select source_id, name, coalesce(slug, source_id::text), short_name, first_name, last_name,
                  date_of_birth, height_cm, preferred_foot, country, position
             from stage_players
           on conflict (source_id) do update
              set short_name = coalesce(excluded.short_name, players.short_name),
                  first_name = coalesce(excluded.first_name, players.first_name),
                  last_name = coalesce(excluded.last_name, players.last_name),
                  date_of_birth = coalesce(excluded.date_of_birth, players.date_of_birth),
                  height_cm = coalesce(excluded.height_cm, players.height_cm),
                  preferred_foot = coalesce(excluded.preferred_foot, players.preferred_foot),
                  country = coalesce(excluded.country, players.country),
                  position = coalesce(excluded.position, players.position)
           returning (xmax = 0) as inserted"""
    ).fetchall()
    players_inserted = sum(1 for (inserted,) in result if inserted)

    memberships_removed = connection.execute(
        """delete from public.player_team_memberships m
            using public.teams t
            where t.id = m.team_id and t.source_id in (select source_id from stage_teams)"""
    ).rowcount
    memberships_written = connection.execute(
        """insert into public.player_team_memberships
                  (player_id, team_id, jersey_number, market_value, contract_until, captured_at)
           select p.id, t.id, m.jersey_number, m.market_value, m.contract_until, m.captured_at
             from stage_memberships m
             join public.players p on p.source_id = m.player_source_id
             join public.teams t   on t.source_id = m.team_source_id
           on conflict (player_id) do update
              set team_id = excluded.team_id, jersey_number = excluded.jersey_number,
                  market_value = excluded.market_value, contract_until = excluded.contract_until,
                  captured_at = excluded.captured_at"""
    ).rowcount
    for table in ("stage_teams", "stage_players", "stage_memberships"):
        connection.execute(f"drop table {table}")
    return SquadCounts(teams_updated, players_inserted, len(result) - players_inserted,
                       memberships_removed, memberships_written)
