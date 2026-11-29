"""Demo: trait search and player similarity on the final 2025 files (tests/2025_AE_tests/).

    .venv/bin/streamlit run apps/streamlit_2025.py

Streamlit is an optional extra: `uv sync --extra app`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

APPS = Path(__file__).resolve().parent
sys.path.insert(0, str(APPS))

from shared import (  # noqa: E402
    POSITION_LABELS, age_years, euro, foot_message, pick_player, player_header, trait_search_page,
)
from statistics_module.search import TraitSearch  # noqa: E402
from statistics_module.search.engine import AGE_REFERENCE_DATE  # noqa: E402
from statistics_module.search.similarity import context_similar_players  # noqa: E402

DATA = APPS.parent / "tests" / "2025_AE_tests"
# Embedding choice -> (search file, weight-optimisation folder prefix, centred?)
EMBEDDINGS = {
    "v3 AE, centred (final)": (DATA / "final_similarity_search_v3_centered.csv", "weight_optimization_v3_centered", True),
    "v2 AE, centred": (DATA / "final_similarity_search_centered.csv", "weight_optimization_centered", True),
    "v2 AE, raw": (DATA / "final_similarity_search_embeddings.csv", "weight_optimization", False),
}
COMPONENT_WEIGHTS = ["player_weight", "team_weight", "league_weight"]
EQUAL = "Equal (1/3 each)"
RECOMMENDED = "Optimised: one set for all positions (3 goals, recommended)"


@st.cache_resource
def trait_engine() -> TraitSearch:
    return TraitSearch.from_directory(DATA)


@st.cache_data
def similarity_data(choice: str) -> pd.DataFrame:
    return pd.read_csv(EMBEDDINGS[choice][0])


@st.cache_data
def weight_options(choice: str) -> dict[str, dict[str, list[float]]]:
    """Weight sets per position from the NSGA-II weight optimisation ("shared" pick)."""
    options: dict[str, dict[str, list[float]]] = {}
    prefix = EMBEDDINGS[choice][1]
    single = DATA / f"{prefix}_single/summary.json"
    if single.is_file():
        for design, block in json.loads(single.read_text())["designs"].items():
            weights = block["positions"]["ALL"]["chosen"]["shared"]["weights"]
            label = RECOMMENDED if design == "3obj" else f"Optimised: one set for all positions ({design[0]} goals)"
            options[label] = {pos: [weights[k] for k in ("player", "team", "league")] for pos in POSITION_LABELS}
    per_position = DATA / f"{prefix}/summary.json"
    if per_position.is_file():
        for design, block in json.loads(per_position.read_text())["designs"].items():
            options[f"Optimised: per position ({design[0]} goals)"] = {
                pos: [b["chosen"]["shared"]["weights"][k] for k in ("player", "team", "league")]
                for pos, b in block["positions"].items()}
    options[EQUAL] = {pos: [1 / 3] * 3 for pos in POSITION_LABELS}
    return options


def similarity_page() -> None:
    st.header("Player similarity")
    with st.sidebar:
        available = [name for name, (path, _, _) in EMBEDDINGS.items() if path.is_file()]
        choice = st.selectbox("Embeddings", available,
                              help="Centred: each position's mean vector is subtracted before cosine, so scores "
                                   "spread over −1…1. v3: autoencoder trained with group-balanced reconstruction "
                                   "and VICReg diversity penalties (the final models).")
        centered = EMBEDDINGS[choice][2]
    data = similarity_data(choice)
    options = weight_options(choice)
    with st.sidebar:
        player_id = pick_player(data)
        source = st.selectbox("Weights", list(options) + ["Custom"])
        exclude_own = st.checkbox("Exclude his own club", value=True)
        limit = st.slider("Players to show", 5, 50, 15, step=5)
    if player_id is None:
        st.info("Type a player name in the sidebar to find similar players.")
        return
    reference = data.loc[data.player_id.eq(player_id)].iloc[0]
    position = reference.player_position

    if source == "Custom":
        base = options[RECOMMENDED if RECOMMENDED in options else EQUAL][position]
        with st.sidebar:
            raw = [st.slider(name, 0.0, 1.0, float(value), 0.01) for name, value in zip(("Player", "Team", "League"), base)]
        if sum(raw) <= 0:
            st.error("At least one weight must be above zero.")
            return
        weights_by_position = {pos: [w / sum(raw) for w in raw] for pos in POSITION_LABELS}
    else:
        weights_by_position = options[source]
    data = data.copy()
    for pos, weights in weights_by_position.items():
        data.loc[data.player_position.eq(pos), COMPONENT_WEIGHTS] = weights
    used = weights_by_position[position]

    player_header(reference, AGE_REFERENCE_DATE)
    st.caption(f"{POSITION_LABELS[position]} · {reference.competition} · weights used: "
               f"player {used[0]:.2f}, team {used[1]:.2f}, league {used[2]:.2f} ({source}) · {choice} embeddings")
    try:
        results = context_similar_players(data, int(player_id), limit=limit, exclude_own_club=exclude_own,
                                          same_foot_for_defenders=True)
    except ValueError as error:
        st.error(str(error))
        return
    foot_message(results.attrs.get("foot_filter", "off"), reference)
    table = results[["player_name", "team_name", "competition", "player_preferred_foot", "similarity_score",
                     "player_cosine", "team_cosine", "league_cosine", "minutesPlayed"]].copy()
    table["age"] = age_years(results.player_date_of_birth, AGE_REFERENCE_DATE)
    table["value"] = results.player_market_value.map(euro)
    table.insert(0, "rank", range(1, len(table) + 1))
    st.dataframe(table.round(3), hide_index=True, width="stretch")
    st.caption("Similarity = weighted sum of player, team and league cosines (same position only). "
               "It compares playing style and context, not overall quality. "
               + ("Centred: 0 = unrelated to the typical player of the position, negative = opposite style."
                  if centered else "Raw: every pair scores high (about 0.8–1.0); compare ranks, not values."))


st.set_page_config(page_title="Player search · 2025 files", layout="wide")
st.sidebar.caption("Data: final 2025 files (tests/2025_AE_tests)")
page = st.sidebar.radio("Page", ["Trait search", "Player similarity"])
st.sidebar.divider()
if page == "Trait search":
    trait_search_page(trait_engine(), AGE_REFERENCE_DATE, "All 8 leagues")
else:
    similarity_page()
