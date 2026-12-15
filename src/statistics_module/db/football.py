"""Write SofaScore data into the football tables.

Every function expects to run inside the caller's transaction, so a
competition-season is either loaded completely or not at all.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from statistics_module.config import snake_case

logger = logging.getLogger(__name__)

STATS_TABLE = "public.player_competition_season_stats"
STATS_KEYS = ("player_id", "team_id", "competition_season_id")
INTEGER_TYPES = {"smallint", "integer", "bigint"}


@dataclass(frozen=True)
class DbCompetition:
    id: int
    slug: str
    source_id: int


@dataclass(frozen=True)
class LoadCounts:
    rows: int
    new_teams: int
    new_players: int
    skipped_rows: int


def competitions_by_slug(connection, slugs) -> dict[str, DbCompetition]:
    rows = connection.execute(
        "select id, slug, source_id from public.competitions where slug = any(%s)", [list(slugs)]
    ).fetchall()
    return {slug: DbCompetition(id_, slug, source_id) for id_, slug, source_id in rows}


def loaded_competition_seasons(connection) -> set[tuple[int, int]]:
    """(competition_id, start_year) pairs that already have statistics rows."""
    rows = connection.execute(
        f"""select distinct cs.competition_id, cs.start_year
              from public.competition_seasons cs
             where exists (select 1 from {STATS_TABLE} s where s.competition_season_id = cs.id)"""
    ).fetchall()
    return {(competition_id, int(year)) for competition_id, year in rows}


def upsert_competition_season(connection, competition_id: int, source_id: int, start_year: int,
                              label: str, is_active: bool) -> int:
    return connection.execute(
        """insert into public.competition_seasons (competition_id, source_id, start_year, label, is_active)
           values (%s, %s, %s, %s, %s)
           on conflict (competition_id, start_year) do update
              set source_id = excluded.source_id, label = excluded.label, is_active = excluded.is_active
           returning id""",
        [competition_id, source_id, start_year, label, is_active],
    ).fetchone()[0]


def stats_metric_columns(connection) -> dict[str, str]:
    """Metric column -> data type, in table order (keys and captured_at excluded)."""
    rows = connection.execute(
        """select column_name, data_type from information_schema.columns
            where table_schema = 'public' and table_name = 'player_competition_season_stats'
            order by ordinal_position"""
    ).fetchall()
    return {name: kind for name, kind in rows if name not in STATS_KEYS and name != "captured_at"}


def prepare_stats_frame(frame: pd.DataFrame, metric_types: dict[str, str]) -> tuple[pd.DataFrame, int]:
    """Rename SofaScore fields to columns, validate types, drop unusable rows.

    Returns the frame with columns player_source_id, player_name, player_slug,
    team_source_id, team_name and every metric column, plus the number of rows dropped.
    """
    renamed = frame.rename(columns={column: snake_case(column) for column in frame.columns})
    identity = renamed.rename(columns={"player_id": "player_source_id", "team_id": "team_source_id"})
    missing = [column for column in metric_types if column not in identity]
    if missing:
        logger.warning("Columns missing from the file (stored as NULL): %s", ", ".join(missing))
    out = pd.DataFrame(index=identity.index)
    for column in ("player_source_id", "team_source_id"):
        out[column] = pd.to_numeric(identity.get(column), errors="coerce")
    for column in ("player_name", "player_slug", "team_name"):
        out[column] = identity.get(column)
    for column, kind in metric_types.items():
        values = pd.to_numeric(identity[column], errors="coerce") if column in identity else pd.Series(
            float("nan"), index=identity.index)
        if kind in INTEGER_TYPES:
            present = values.dropna()
            if not (present == present.round()).all():
                raise ValueError(f"Column {column} has non-whole values but is {kind} in the database")
            values = values.astype("Int64")
        out[column] = values

    before = len(out)
    out = out.dropna(subset=["player_source_id", "team_source_id", "player_name", "team_name"])
    out = out.drop_duplicates(subset=["player_source_id", "team_source_id"], keep="first")
    out["player_source_id"] = out["player_source_id"].astype("int64")
    out["team_source_id"] = out["team_source_id"].astype("int64")
    return out.reset_index(drop=True), before - len(out)


def load_competition_season_stats(connection, competition_season_id: int, frame: pd.DataFrame,
                                  captured_at: datetime) -> LoadCounts:
    """Insert new teams and players, then insert or update every statistics row."""
    metric_types = stats_metric_columns(connection)
    prepared, dropped = prepare_stats_frame(frame, metric_types)
    metrics = list(metric_types)

    connection.execute(f"create temp table stage_stats on commit drop as select * from {STATS_TABLE} with no data")
    connection.execute("""alter table stage_stats
                            drop column player_id, drop column team_id,
                            add column player_source_id bigint, add column team_source_id bigint,
                            add column player_name text, add column player_slug text, add column team_name text""")
    stage_columns = ["player_source_id", "player_name", "player_slug", "team_source_id", "team_name",
                     "competition_season_id", *metrics, "captured_at"]
    with connection.cursor() as cursor:
        with cursor.copy(f"copy stage_stats ({', '.join(stage_columns)}) from stdin") as copy:
            for record in prepared.itertuples(index=False):
                row = record._asdict()
                copy.write_row([
                    row["player_source_id"], row["player_name"], _text(row["player_slug"]),
                    row["team_source_id"], row["team_name"], competition_season_id,
                    *(_value(row[column]) for column in metrics), captured_at,
                ])

    new_teams = connection.execute(
        """insert into public.teams (source_id, name)
           select distinct on (team_source_id) team_source_id, team_name
             from stage_stats order by team_source_id
           on conflict (source_id) do nothing"""
    ).rowcount
    new_players = connection.execute(
        """insert into public.players (source_id, name, slug)
           select distinct on (player_source_id) player_source_id, player_name,
                  coalesce(player_slug, player_source_id::text)
             from stage_stats order by player_source_id
           on conflict (source_id) do nothing"""
    ).rowcount
    metric_list = ", ".join(metrics)
    updates = ", ".join(f"{column} = excluded.{column}" for column in [*metrics, "captured_at"])
    rows = connection.execute(
        f"""insert into {STATS_TABLE} (player_id, team_id, competition_season_id, {metric_list}, captured_at)
            select p.id, t.id, s.competition_season_id, {', '.join('s.' + c for c in metrics)}, s.captured_at
              from stage_stats s
              join public.players p on p.source_id = s.player_source_id
              join public.teams t   on t.source_id = s.team_source_id
            on conflict (player_id, team_id, competition_season_id) do update set {updates}"""
    ).rowcount
    connection.execute("drop table stage_stats")
    return LoadCounts(rows=rows, new_teams=new_teams, new_players=new_players, skipped_rows=dropped)


def replace_competition_season_stats(connection, competition_season_id: int, frame: pd.DataFrame,
                                     captured_at: datetime) -> tuple[LoadCounts, int]:
    """Replace a competition-season's statistics with a full new snapshot.

    Rows in the snapshot are upserted (so their scouting_players extension rows stay);
    then rows of players no longer in the snapshot (or now filed under another club)
    are removed, which also removes their scouting row (on delete cascade). Returns
    the load counts and the number of rows removed.
    """
    counts = load_competition_season_stats(connection, competition_season_id, frame, captured_at)
    deleted = connection.execute(
        f"delete from {STATS_TABLE} where competition_season_id = %s and captured_at <> %s",
        [competition_season_id, captured_at],
    ).rowcount
    return counts, deleted


EXCLUDED_ROWS_SQL = f"""
select s.player_id, s.team_id, s.competition_season_id, p.name, t.name, c.slug, cs.start_year
  from {STATS_TABLE} s
  join public.players p             on p.id = s.player_id
  join public.teams t               on t.id = s.team_id
  join public.competition_seasons cs on cs.id = s.competition_season_id
  join public.competitions c        on c.id = cs.competition_id
 where cs.start_year = %s and c.slug = %s and t.name = any(%s)
"""


def find_excluded_club_rows(connection, excluded_clubs: dict[int, dict[str, frozenset[str]]]) -> list[tuple]:
    """Statistics rows of clubs listed in excluded_clubs: (player_id, team_id, cs_id, player, team, slug, year)."""
    rows = []
    for year, by_slug in sorted(excluded_clubs.items()):
        for slug, names in sorted(by_slug.items()):
            rows += connection.execute(EXCLUDED_ROWS_SQL, [year, slug, sorted(names)]).fetchall()
    return rows


def delete_stats_rows(connection, rows: list[tuple]) -> int:
    deleted = 0
    for player_id, team_id, competition_season_id, *_ in rows:
        deleted += connection.execute(
            f"delete from {STATS_TABLE} where player_id = %s and team_id = %s and competition_season_id = %s",
            [player_id, team_id, competition_season_id],
        ).rowcount
    return deleted


def competition_season_state(connection, competition_id: int, start_year: int) -> bool | None:
    """is_active of that competition-season, or None if it does not exist yet."""
    row = connection.execute(
        "select is_active from public.competition_seasons where competition_id = %s and start_year = %s",
        [competition_id, start_year],
    ).fetchone()
    return None if row is None else bool(row[0])


def _value(value):
    if value is None or value is pd.NA:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if hasattr(value, "item"):  # numpy scalar -> Python
        return value.item()
    return value


def _text(value):
    value = _value(value)
    return None if value is None else str(value)
