"""Demo: trait search and player similarity on the scouting tables in Supabase.

    .venv/bin/streamlit run apps/streamlit_supabase.py

Needs DATABASE_URL in statistics-module/.env and a season loaded by the scouting
pipeline (python -m statistics_module.pipelines.scouting). Similarity uses the
database function similar_players (same position, own club excluded, fixed weights);
trait search uses the same engine as the 2025 demo on scouting_players.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

APPS = Path(__file__).resolve().parent
sys.path.insert(0, str(APPS))

from shared import (  # noqa: E402
    POSITION_LABELS, age_years, euro, foot_message, pick_player, player_header, trait_search_page,
)
from statistics_module.db import connect  # noqa: E402
from statistics_module.search import TraitSearch  # noqa: E402
from statistics_module.search import supabase  # noqa: E402
from statistics_module.search.similarity import foot_matches  # noqa: E402

WEIGHTS = {"player": 0.3823, "team": 0.3873, "league": 0.2304}  # inside the SQL function similar_players


@st.cache_resource
def connection():
    return connect(autocommit=True)


@st.cache_resource
def trait_engine(season: int) -> TraitSearch:
    return TraitSearch(supabase.load_season(connection(), season))


@st.cache_data
def players(season: int) -> pd.DataFrame:
    return supabase.season_players(connection(), season)


def season_label(season: int) -> str:
    return f"{season}/{str(season + 1)[-2:]}"


def similarity_page(season: int, age_reference: str) -> None:
    st.header("Player similarity")
    data = players(season)
    with st.sidebar:
        player_id = pick_player(data)
        same_foot = st.checkbox("Defenders: same preferred foot only", value=True)
        limit = st.slider("Players to show", 5, 50, 15, step=5)
    if player_id is None:
        st.info("Type a player name in the sidebar to find similar players.")
        return
    reference = data.loc[data.player_id.eq(player_id)].iloc[0]
    position = reference.player_position
    player_header(reference, age_reference)
    st.caption(f"{POSITION_LABELS[position]} · {reference.competition_name} · season {season_label(season)} · "
               f"weights: player {WEIGHTS['player']}, team {WEIGHTS['team']}, league {WEIGHTS['league']} "
               "(database function similar_players)")

    results = supabase.similar_players(connection(), player_id, season, limit=500)
    results = results.merge(data, on="player_id", how="left")
    foot_filter = "off"
    if same_foot and position == "D":
        if reference.player_preferred_foot in ("Left", "Right", "Both"):
            results = results[foot_matches(reference.player_preferred_foot, results.player_preferred_foot)]
            foot_filter = f"applied: {reference.player_preferred_foot}"
        else:
            foot_filter = "not applied: unknown foot"
    foot_message(foot_filter, reference)
    results = results.head(limit)
    table = results[["player_name", "team_name", "competition_name", "player_preferred_foot", "score",
                     "cos_player", "cos_team", "cos_league", "minutesPlayed"]].copy()
    table["age"] = age_years(results.player_date_of_birth, age_reference)
    table["value"] = results.player_market_value.map(euro)
    table.insert(0, "rank", range(1, len(table) + 1))
    st.dataframe(table.round(3), hide_index=True, width="stretch")
    st.caption("Similarity = weighted sum of player, team and league cosines of centred vectors (same position, "
               "own club excluded). 0 = unrelated to the typical player of the position, negative = opposite style. "
               "It compares playing style and context, not overall quality.")


st.set_page_config(page_title="Player search · Supabase", layout="wide")
try:
    seasons = supabase.available_seasons(connection())
except Exception as error:  # noqa: BLE001 - show any connection problem in the page
    st.error(f"Cannot read Supabase: {error}")
    st.stop()
if not seasons:
    st.warning("No scouting data in Supabase yet. Run `python -m statistics_module.pipelines.scouting` first.")
    st.stop()
season = st.sidebar.selectbox("Season", seasons, format_func=season_label)
age_reference = f"{season + 1}-06-30"
st.sidebar.caption(f"Data: Supabase scouting tables · {len(players(season))} players")
page = st.sidebar.radio("Page", ["Trait search", "Player similarity"])
st.sidebar.divider()
if page == "Trait search":
    leagues = players(season).competition.nunique()
    trait_search_page(trait_engine(season), age_reference, f"All {leagues} leagues")
else:
    similarity_page(season, age_reference)
