"""Trait search and similarity over the scouting tables in Supabase.

`load_season` builds the player table trait search expects (same columns as the 2025
files) from scouting_players joined with the statistics row it extends (minutes and
single-statistic sample counts), players, teams and current squads. `similar_players`
calls the database function of the same name. Player ids are our database ids (players.id).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from statistics_module.config import snake_case
from statistics_module.scouting.build import SAMPLE_COLUMNS, STATS_SAMPLE_COLUMNS, sample_column_name
from statistics_module.search.data import (
    SearchData, add_extra_risk_columns, fix_zero_shot_players, physical_unavailable_leagues, style_links,
)

RENAMES = {
    "position": "player_position", "minutes_played": "minutesPlayed", "matches_started": "matchesStarted",
    "date_of_birth": "player_date_of_birth", "height_cm": "player_height_cm",
    "preferred_foot": "player_preferred_foot", "country": "player_country_name",
    "market_value": "player_market_value", "error_lead_to_goal": "errorLeadToGoal", "red_cards": "redCards",
    "aerial_lost": "aerialLost", "duel_lost": "duelLost",
    **{sample_column_name(source): source for source in SAMPLE_COLUMNS},
}
TEXT_COLUMNS = {"player_name", "player_slug", "team_name", "competition", "competition_name", "player_position",
                "player_preferred_foot", "player_country_name", "player_date_of_birth"}
STATS_SAMPLES_SQL = ", ".join(f"s.{snake_case(source)} as {sample_column_name(source)}"
                              for source in STATS_SAMPLE_COLUMNS)

PLAYERS_SQL = f"""
select sp.*, cs.start_year, p.name as player_name, p.slug as player_slug, p.date_of_birth::text as date_of_birth,
       p.height_cm, p.preferred_foot, p.country, t.name as team_name, c.slug as competition,
       c.name as competition_name, m.market_value, s.minutes_played, s.appearances, s.matches_started,
       s.error_lead_to_goal, s.red_cards, s.aerial_lost, s.duel_lost, {STATS_SAMPLES_SQL}
  from public.scouting_players sp
  join public.player_competition_season_stats s
    on (s.player_id, s.team_id, s.competition_season_id) = (sp.player_id, sp.team_id, sp.competition_season_id)
  join public.players p on p.id = sp.player_id
  join public.teams t on t.id = sp.team_id
  join public.competition_seasons cs on cs.id = sp.competition_season_id
  join public.competitions c on c.id = cs.competition_id
  left join public.player_team_memberships m on m.player_id = sp.player_id
 where cs.start_year = %s
"""


def available_seasons(connection) -> list[int]:
    return [row[0] for row in connection.execute(
        """select distinct cs.start_year from public.scouting_players sp
             join public.competition_seasons cs on cs.id = sp.competition_season_id
            order by 1 desc""").fetchall()]


def season_players(connection, season: int) -> pd.DataFrame:
    cursor = connection.execute(PLAYERS_SQL, [season])
    frame = pd.DataFrame(cursor.fetchall(), columns=[d.name for d in cursor.description]).rename(columns=RENAMES)
    for column in frame.columns:
        if column not in TEXT_COLUMNS:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def load_season(connection, season: int) -> SearchData:
    """Trait-search data for a season: the same preparation as the 2025 file loader."""
    players = season_players(connection, season)
    if players.empty:
        raise ValueError(f"No scouting players for season {season}; run the scouting pipeline first.")
    players = fix_zero_shot_players(players)
    unavailable = physical_unavailable_leagues(players)
    players = add_extra_risk_columns(players, None)
    players["extra_team_minutes_share"] = players.minutesPlayed / (players.team_matches_played * 90)
    players = players.reset_index(drop=True)
    return SearchData(players=players, physical_unavailable=unavailable, links=style_links(players))


def similar_players(connection, player_id: int, season: int, limit: int = 200) -> pd.DataFrame:
    """Rows of the database function similar_players (own club excluded, same position)."""
    cursor = connection.execute("select * from public.similar_players(%s, %s::smallint, %s)",
                                [int(player_id), season, int(limit)])
    return pd.DataFrame(cursor.fetchall(), columns=[d.name for d in cursor.description])


def parse_vector(text: str) -> np.ndarray:
    return np.array([float(value) for value in str(text).strip("[]").split(",")])
