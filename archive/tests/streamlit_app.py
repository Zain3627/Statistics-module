"""Interactive test app for trait search and player similarity (2025 v2 cohort).

Run from statistics-module (Streamlit is an optional extra: `uv sync --extra app`):
    .venv/bin/streamlit run tests/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
import unicodedata
from pathlib import Path

import pandas as pd
import streamlit as st

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT / "src"))

from statistics_module.team_embedding.search import context_similar_players  # noqa: E402
from statistics_module.trait_search import Filters, Rule, TraitSearch  # noqa: E402
from statistics_module.trait_search.catalogue import (  # noqa: E402
    GROUP_ORDER, GROUPS, POSITION_NAMES, SEARCHABLE_BY_KEY, is_style, traits_for_position,
)
from statistics_module.trait_search.engine import AGE_REFERENCE_DATE  # noqa: E402

DATA = MODULE_ROOT / "data/processed/2025"
# Embedding choice -> (search file, weight-optimisation folder prefix, centred?)
EMBEDDINGS = {
    "v3 AE, centred": (DATA / "final_similarity_search_v3_centered.csv", "weight_optimization_v3_centered", True),
    "v2 AE, centred": (DATA / "final_similarity_search_centered.csv", "weight_optimization_centered", True),
    "v2 AE, raw": (DATA / "final_similarity_search_embeddings.csv", "weight_optimization", False),
}
POSITION_LABELS = {"G": "Goalkeeper", "D": "Defender", "M": "Midfielder", "F": "Forward"}
COMPONENT_WEIGHTS = ["player_weight", "team_weight", "league_weight"]


@st.cache_resource
def trait_engine() -> TraitSearch:
    return TraitSearch.from_directory(DATA)


@st.cache_data
def similarity_data(choice: str) -> pd.DataFrame:
    return pd.read_csv(EMBEDDINGS[choice][0])


def age_years(dates: pd.Series) -> pd.Series:
    birth = pd.to_datetime(dates, errors="coerce", utc=True).dt.tz_localize(None)
    return ((pd.Timestamp(AGE_REFERENCE_DATE) - birth).dt.days / 365.25).round(1)


def euro(value: float) -> str:
    if pd.isna(value):
        return "unknown"
    return f"€{value / 1e6:.1f}M" if value >= 1e6 else f"€{value / 1e3:.0f}k"


# --------------------------------------------------------------------------- trait search
GROUP_HINTS = {
    "Passing & ball security": "How involved he is in build-up, where he passes, and how safely he keeps the ball.",
    "Distribution & width": "Long balls, lofted passes and crosses: how often and how accurately.",
    "Chance creation": "Setting up shots and goals for teammates.",
    "Ball carrying": "Taking players on with the ball and drawing fouls.",
    "Shooting & scoring": "Shot volume, chance quality, goals and finishing.",
    "Defending & pressing": "Winning the ball back, defensive actions and mistakes.",
    "Duels & aerial": "Physical contests on the ground and in the air.",
    "Discipline & physical": "Fouls, cards, running distance and sprints.",
    "Goalkeeping": "Shot stopping, claiming crosses and coming off the line.",
}
DIRECTION_TAGS = {"higher": "↑ more is better", "lower": "↓ less is better"}


def choose_traits(position: str) -> list[Rule]:
    """Step 1: tick traits group by group (one tab per group). Step 2: set importance."""
    traits = traits_for_position(position)
    groups = [g for g in GROUP_ORDER if any(GROUPS[t.category] == g for t in traits)]
    checked = lambda key: st.session_state.get(f"c_{position}_{key}", False)  # noqa: E731

    st.subheader("1. Choose traits")
    top = st.columns([4, 1])
    top[0].caption("Each tab is a group of related traits. Tick as many as you like, from any group.")
    if top[1].button("Clear all", width="stretch"):
        for trait in traits:
            st.session_state[f"c_{position}_{trait.key}"] = False
    labels = []
    for group in groups:
        count = sum(checked(t.key) for t in traits if GROUPS[t.category] == group)
        labels.append(f"{group} ({count})" if count else group)
    for tab, group in zip(st.tabs(labels), groups):
        with tab:
            st.caption(GROUP_HINTS.get(group, ""))
            members = [t for t in traits if GROUPS[t.category] == group]
            columns = st.columns(2)
            for i, trait in enumerate(members):
                tag = "⇅ style: you choose high or low" if is_style(trait) else DIRECTION_TAGS[trait.default_direction]
                columns[i % 2].checkbox(f"{trait.label}  ·  {tag}", key=f"c_{position}_{trait.key}",
                                        help=trait.warning or None)

    selected = [t for t in traits if checked(t.key)]
    if not selected:
        return []
    st.subheader("2. Set importance")
    st.caption("1 = nice to have, 5 = essential. For style traits, choose which end you want.")
    rules = []
    for trait in selected:
        name, weight_col, end_col = st.columns([3, 3, 2])
        name.markdown(f"**{trait.label}**  \n<span style='font-size:0.8em'>{GROUPS[trait.category]}</span>",
                      unsafe_allow_html=True)
        weight = weight_col.slider("Importance", 1, 5, 3, key=f"w_{position}_{trait.key}",
                                   label_visibility="collapsed")
        if is_style(trait):
            end = end_col.radio("End", ["high", "low"], key=f"e_{position}_{trait.key}", horizontal=True,
                                label_visibility="collapsed")
        else:
            end = None
            end_col.caption(DIRECTION_TAGS[trait.default_direction])
        rules.append(Rule(trait.key, weight, end))
    total = sum(rule.weight for rule in rules)
    st.caption("Share of the score: " + " · ".join(
        f"{SEARCHABLE_BY_KEY[r.trait].label} {100 * r.weight / total:.0f}%" for r in rules))
    st.subheader("3. Results")
    return rules


def trait_search_page() -> None:
    st.header("Trait search")
    search = trait_engine()
    players = search.data.players

    with st.sidebar:
        position = st.selectbox("Position", list(POSITION_LABELS), format_func=POSITION_LABELS.get, index=2)
        view = st.radio("Compare against", ["all", "own"], horizontal=True,
                        format_func={"all": "All 8 leagues", "own": "His own league"}.get)
        with st.expander("Filters"):
            leagues = st.multiselect("Leagues", sorted(players.competition.unique()))
            use_age = st.checkbox("Age range")
            ages = st.slider("Age at 30 Jun 2026", 16, 43, (16, 43), disabled=not use_age)
            max_value_m = st.number_input("Max market value (€M, 0 = no limit)", 0.0, 300.0, 0.0, step=1.0)
            foot = st.selectbox("Preferred foot", ["Any", "Left", "Right"])
            min_minutes = st.number_input("Min minutes", 450, 3500, 450, step=90)
            min_height = st.number_input("Min height (cm, 0 = no limit)", 0, 210, 0)
            teams = players[players.player_position.eq(position)][["team_id", "team_name"]].drop_duplicates()
            exclude = st.selectbox("Exclude team", [None] + sorted(teams.team_name.tolist()))
            st.caption("Age, value, foot and height filters drop players whose personal information is unknown.")
        limit = st.slider("Players to show", 5, 100, 20, step=5)

    rules = choose_traits(position)
    if not rules:
        st.info(f"Tick one or more traits for {POSITION_NAMES[position]} above.")
        return
    exclude_id = None if exclude is None else teams.loc[teams.team_name.eq(exclude), "team_id"].iloc[0]
    filters = Filters(
        leagues=leagues or None, min_age=ages[0] if use_age else None, max_age=ages[1] if use_age else None,
        max_value=max_value_m * 1e6 if max_value_m else None, foot=None if foot == "Any" else foot,
        min_minutes=min_minutes if min_minutes > 450 else None, min_height=min_height or None,
        exclude_team_id=exclude_id,
    )
    try:
        result = search.search(position, rules, view=view, filters=filters, limit=limit)
    except ValueError as error:
        st.error(str(error))
        return

    st.caption("Search: " + " · ".join(f"{r['label']} ({r['direction']}, {r['share']}%)" for r in result.rules))
    st.dataframe(result.table.drop(columns="player_id"), hide_index=True, width="stretch")
    col1, col2 = st.columns(2)
    with col1.expander(f"Removed players ({sum(result.removed.values())})"):
        for reason, count in sorted(result.removed.items(), key=lambda item: -item[1]):
            st.write(f"{count} · {reason}")
    with col2.expander("Notes and limitations"):
        for note in result.notes:
            st.write(f"- {note}")

    st.subheader("Player insights")
    for record in result.players:
        with st.expander(f"#{record['rank']} {record['player_name']} · {record['team_name']} · "
                         f"score {record['score']}"):
            breakdown = pd.DataFrame(record["breakdown"])[
                ["label", "value_text", "score", "share", "points", "pct_all", "pct_league", "attempts"]]
            breakdown.columns = ["Trait", "Value", "Score (0–100)", "Weight %", "Points", "Better than % (all)",
                                 "Better than % (league)", "Attempts"]
            st.dataframe(breakdown, hide_index=True, width="stretch")
            for title, lines, show in (("Strengths", record["strengths"], st.success),
                                       ("Weak points", record["weak_points"], st.warning),
                                       ("Hidden risks", record["hidden_risks"], st.error),
                                       ("Warnings", record["warnings"], st.info)):
                if lines:
                    show(f"**{title}**\n\n" + "\n".join(f"- {line}" for line in lines))
            st.markdown(f"**Team style** · {record['team_name']} (0–100 within its league)")
            for col, (label, value) in zip(st.columns(len(record["team_style"])), record["team_style"].items()):
                col.metric(label, "n/a" if value is None else value)
            if record["team_notes"]:
                st.info("\n".join(f"- {note}" for note in record["team_notes"]))


# --------------------------------------------------------------------------- similarity
EQUAL = "Equal (1/3 each)"
RECOMMENDED = "Optimised: one set for all positions (3 goals, recommended)"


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


def plain(text: str) -> str:
    """Lower case without accents, so 'guler' finds 'Güler'."""
    return "".join(c for c in unicodedata.normalize("NFKD", str(text)) if not unicodedata.combining(c)).casefold()


def pick_player(data: pd.DataFrame) -> int | None:
    query = st.text_input("Type a player name", placeholder="e.g. Pedri, Salah, Güler")
    if not query.strip():
        st.caption("Start typing part of a name (accents are optional).")
        return None
    words = plain(query).split()
    names = data.player_name.map(plain)
    matches = data[names.map(lambda name: all(word in name for word in words))]
    if matches.empty:
        st.warning(f"No player matches '{query}'.")
        return None
    matches = matches.sort_values("minutesPlayed", ascending=False).head(30)
    labels = {row.player_id: f"{row.player_name} — {row.team_name} ({row.player_position}, {row.competition})"
              for row in matches.itertuples()}
    if len(matches) == 1:
        st.caption(f"Selected: {next(iter(labels.values()))}")
        return int(matches.player_id.iloc[0])
    return int(st.radio(f"{len(matches)} matching players", list(labels), format_func=labels.get))


def similarity_page() -> None:
    st.header("Player similarity")
    with st.sidebar:
        available = [name for name, (path, _, _) in EMBEDDINGS.items() if path.is_file()]
        choice = st.selectbox("Embeddings", available,
                              help="Centred: each position's mean vector is subtracted before cosine, so scores "
                                   "spread over −1…1. v3: autoencoder trained with group-balanced reconstruction "
                                   "and VICReg diversity penalties.")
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

    cols = st.columns(5)
    cols[0].metric("Player", reference.player_name)
    cols[1].metric("Team", reference.team_name)
    cols[2].metric("Minutes", int(reference.minutesPlayed))
    age = age_years(pd.Series([reference.player_date_of_birth]))[0]
    cols[3].metric("Age", "unknown" if pd.isna(age) else age)
    cols[4].metric("Value", euro(reference.player_market_value))
    st.caption(f"{POSITION_LABELS[position]} · {reference.competition} · weights used: "
               f"player {used[0]:.2f}, team {used[1]:.2f}, league {used[2]:.2f} ({source}) · "
               f"{choice} embeddings")

    try:
        results = context_similar_players(data, int(player_id), limit=limit, exclude_own_club=exclude_own,
                                          same_foot_for_defenders=True)
    except ValueError as error:
        st.error(str(error))
        return
    foot_filter = results.attrs.get("foot_filter", "off")
    if foot_filter.startswith("applied"):
        st.info(f"Defender search: only players with the same preferred foot as {reference.player_name} "
                f"({reference.player_preferred_foot}; 'Both' counts as either foot, unknown foot is left out).")
    elif foot_filter.startswith("not applied"):
        st.warning(f"{reference.player_name}'s preferred foot is unknown, so defenders of every foot are shown.")
    table = results[["player_name", "team_name", "competition", "player_preferred_foot", "similarity_score", "player_cosine",
                     "team_cosine", "league_cosine", "minutesPlayed"]].copy()
    table["age"] = age_years(results.player_date_of_birth)
    table["value"] = results.player_market_value.map(euro)
    table.insert(0, "rank", range(1, len(table) + 1))
    st.dataframe(table.round(3), hide_index=True, width="stretch")
    st.caption("Similarity = weighted sum of player, team and league cosines (same position only). "
               "It compares playing style and context, not overall quality. "
               + ("Centred: 0 = unrelated to the typical player of the position, negative = opposite style."
                  if centered else "Raw: every pair scores high (about 0.8–1.0); compare ranks, not values."))


st.set_page_config(page_title="Player search test", layout="wide")
page = st.sidebar.radio("Page", ["Trait search", "Player similarity"])
st.sidebar.divider()
trait_search_page() if page == "Trait search" else similarity_page()
