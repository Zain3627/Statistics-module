"""Read a season's domestic data for the scouting build; replace the season's scouting rows."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from statistics_module.config import snake_case
from statistics_module.db.football import _value

EMBEDDING_COLUMNS = [f"e{i:02d}" for i in range(16)]


@dataclass
class SeasonData:
    rows: pd.DataFrame              # one row per player/team: SofaScore ids, names, competition, camelCase stats
    positions: dict[str, str]       # SofaScore player id (str) -> G/D/M/F
    league_names: dict[str, str]
    active: dict[str, bool]         # competition slug -> competition_seasons.is_active
    missing_leagues: list[str]


def read_season(connection, season: int, leagues: list[str], detailed_fields: list[str]) -> SeasonData:
    fields = {snake_case(field): field for field in detailed_fields}
    seasons = connection.execute(
        """select c.slug, c.name, cs.is_active from public.competition_seasons cs
             join public.competitions c on c.id = cs.competition_id
            where cs.start_year = %s and c.slug = any(%s)""", [season, list(leagues)]).fetchall()
    league_names = {slug: name for slug, name, _ in seasons}
    active = {slug: bool(is_active) for slug, _, is_active in seasons}
    metric_list = ", ".join(f"s.{column}" for column in fields)
    cursor = connection.execute(
        f"""select p.source_id as player_id, p.name as player_name, p.slug as player_slug,
                   t.source_id as team_id, t.name as team_name, c.slug as competition, {metric_list}
              from public.player_competition_season_stats s
              join public.competition_seasons cs on cs.id = s.competition_season_id
              join public.competitions c on c.id = cs.competition_id
              join public.players p on p.id = s.player_id
              join public.teams t on t.id = s.team_id
             where cs.start_year = %s and c.slug = any(%s)""", [season, list(leagues)])
    columns = [description.name for description in cursor.description]
    rows = pd.DataFrame(cursor.fetchall(), columns=columns).rename(columns=fields)
    for column in fields.values():
        rows[column] = pd.to_numeric(rows[column], errors="coerce")
    present = set(rows.competition) if len(rows) else set()
    positions = dict(connection.execute(
        """select p.source_id::text, p.position from public.players p
            where p.position is not null and p.source_id = any(%s)""",
        [[int(x) for x in rows.player_id.unique()] if len(rows) else []]).fetchall())
    return SeasonData(rows, positions, league_names, active, [s for s in leagues if s not in present])


def _copy(connection, table: str, columns: list[str], frame: pd.DataFrame) -> None:
    with connection.cursor() as cursor:
        with cursor.copy(f"copy {table} ({', '.join(columns)}) from stdin") as copy:
            for record in frame[columns].itertuples(index=False):
                copy.write_row([_value(value) for value in record])


def _vector_text(frame: pd.DataFrame) -> pd.Series:
    values = frame[EMBEDDING_COLUMNS].to_numpy(dtype=float)
    return pd.Series(["[" + ",".join(f"{v:.9g}" for v in row) + "]" for row in values], index=frame.index)


@dataclass(frozen=True)
class UploadCounts:
    deleted: dict[str, int]
    inserted: dict[str, int]


def replace_season(connection, season: int, players: pd.DataFrame, player_vectors: pd.DataFrame,
                   team_vectors: pd.DataFrame, league_vectors: pd.DataFrame) -> UploadCounts:
    """Delete the season's rows from the 4 scouting tables and insert the new ones (caller's transaction)."""
    deleted = {
        "player_embeddings": connection.execute(
            "delete from public.player_embeddings where start_year = %s", [season]).rowcount,
    }
    for table in ("scouting_players", "team_embeddings", "league_embeddings"):
        deleted[table] = connection.execute(
            f"""delete from public.{table} where competition_season_id in
                  (select id from public.competition_seasons where start_year = %s)""", [season]).rowcount

    wide = [c for c in players.columns if c not in ("player_source_id", "team_source_id", "competition")]
    stage_columns = ["player_source_id", "team_source_id", "competition", *wide]
    connection.execute("create temp table stage_scouting on commit drop as "
                       "select * from public.scouting_players with no data")
    connection.execute("""alter table stage_scouting drop column player_id, drop column team_id,
                            drop column competition_season_id,
                            add column player_source_id bigint, add column team_source_id bigint,
                            add column competition text""")
    _copy(connection, "stage_scouting", stage_columns, players)
    # Every row extends a statistics row (foreign key); a row without one is not inserted and fails the count check.
    inserted = {"scouting_players": connection.execute(
        f"""insert into public.scouting_players (player_id, team_id, competition_season_id, {', '.join(wide)})
            select p.id, t.id, cs.id, {', '.join('s.' + c for c in wide)}
              from stage_scouting s
              join public.players p on p.source_id = s.player_source_id
              join public.teams t on t.source_id = s.team_source_id
              join public.competitions c on c.slug = s.competition
              join public.competition_seasons cs on cs.competition_id = c.id and cs.start_year = %s
              join public.player_competition_season_stats st
                on (st.player_id, st.team_id, st.competition_season_id) = (p.id, t.id, cs.id)""",
        [season]).rowcount}

    connection.execute("create temp table stage_vectors (player_source_id bigint, team_source_id bigint, "
                       "competition text, position char(1), embedding text) on commit drop")
    frames = {
        "player": player_vectors.assign(embedding=_vector_text(player_vectors), team_source_id=None,
                                        competition=None, position=None),
        "team": team_vectors.assign(embedding=_vector_text(team_vectors), player_source_id=None),
        "league": league_vectors.assign(embedding=_vector_text(league_vectors), player_source_id=None,
                                        team_source_id=None),
    }
    for kind, frame in frames.items():
        connection.execute("truncate stage_vectors")
        _copy(connection, "stage_vectors",
              ["player_source_id", "team_source_id", "competition", "position", "embedding"], frame)
        if kind == "player":
            sql = """insert into public.player_embeddings (player_id, start_year, embedding)
                     select p.id, %s, s.embedding::extensions.vector from stage_vectors s
                       join public.players p on p.source_id = s.player_source_id"""
        elif kind == "team":
            sql = """insert into public.team_embeddings (team_id, competition_season_id, position, embedding)
                     select t.id, cs.id, s.position, s.embedding::extensions.vector from stage_vectors s
                       join public.teams t on t.source_id = s.team_source_id
                       join public.competitions c on c.slug = s.competition
                       join public.competition_seasons cs on cs.competition_id = c.id and cs.start_year = %s"""
        else:
            sql = """insert into public.league_embeddings (competition_season_id, position, embedding)
                     select cs.id, s.position, s.embedding::extensions.vector from stage_vectors s
                       join public.competitions c on c.slug = s.competition
                       join public.competition_seasons cs on cs.competition_id = c.id and cs.start_year = %s"""
        inserted[f"{kind}_embeddings"] = connection.execute(sql, [season]).rowcount
    connection.execute("drop table stage_scouting")
    connection.execute("drop table stage_vectors")
    expected = {"scouting_players": len(players), "player_embeddings": len(player_vectors),
                "team_embeddings": len(team_vectors), "league_embeddings": len(league_vectors)}
    short = {table: (inserted[table], count) for table, count in expected.items() if inserted[table] != count}
    if short:
        raise ValueError(f"Rows could not be matched to the database (inserted, expected): {short}")
    return UploadCounts(deleted, inserted)
