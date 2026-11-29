"""Streamlit pieces shared by the 2025 demo and the Supabase demo."""

from __future__ import annotations

import unicodedata

import pandas as pd
import streamlit as st

from statistics_module.search import Filters, Rule, TraitSearch
from statistics_module.search.catalogue import (
    GROUP_ORDER, GROUPS, POSITION_NAMES, SEARCHABLE_BY_KEY, is_style, traits_for_position,
)

POSITION_LABELS = {"G": "Goalkeeper", "D": "Defender", "M": "Midfielder", "F": "Forward"}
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


def age_years(dates: pd.Series, reference: str) -> pd.Series:
    birth = pd.to_datetime(dates, errors="coerce", utc=True).dt.tz_localize(None)
    return ((pd.Timestamp(reference) - birth).dt.days / 365.25).round(1)


def euro(value: float) -> str:
    if pd.isna(value):
        return "unknown"
    return f"€{value / 1e6:.1f}M" if value >= 1e6 else f"€{value / 1e3:.0f}k"


def plain(text: str) -> str:
    """Lower case without accents, so 'guler' finds 'Güler'."""
    return "".join(c for c in unicodedata.normalize("NFKD", str(text)) if not unicodedata.combining(c)).casefold()


# ----------------------------------------------------------------------------- trait search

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


def trait_search_page(search: TraitSearch, age_reference: str, league_count_label: str) -> None:
    """Sidebar filters, trait selection, ranked table and per-player insights."""
    st.header("Trait search")
    players = search.data.players
    reference_label = pd.Timestamp(age_reference).strftime("%d %b %Y")
    floor = int(pd.to_numeric(players.minutesPlayed, errors="coerce").min())  # cohort minimum (450 in 2025)
    with st.sidebar:
        position = st.selectbox("Position", list(POSITION_LABELS), format_func=POSITION_LABELS.get, index=2)
        view = st.radio("Compare against", ["all", "own"], horizontal=True,
                        format_func={"all": league_count_label, "own": "His own league"}.get)
        with st.expander("Filters"):
            leagues = st.multiselect("Leagues", sorted(players.competition.unique()))
            use_age = st.checkbox("Age range")
            ages = st.slider(f"Age at {reference_label}", 16, 43, (16, 43), disabled=not use_age)
            max_value_m = st.number_input("Max market value (€M, 0 = no limit)", 0.0, 300.0, 0.0, step=1.0)
            foot = st.selectbox("Preferred foot", ["Any", "Left", "Right"])
            min_minutes = st.number_input("Min minutes", floor, 4000, floor, step=90)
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
        min_minutes=min_minutes if min_minutes > floor else None, min_height=min_height or None,
        exclude_team_id=exclude_id, age_reference_date=age_reference,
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


# ----------------------------------------------------------------------------- similarity

def pick_player(data: pd.DataFrame) -> int | None:
    """Name search box (accents optional) -> chosen player id, or None."""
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


def player_header(reference: pd.Series, age_reference: str) -> None:
    cols = st.columns(5)
    cols[0].metric("Player", reference.player_name)
    cols[1].metric("Team", reference.team_name)
    cols[2].metric("Minutes", int(reference.minutesPlayed))
    age = age_years(pd.Series([reference.player_date_of_birth]), age_reference)[0]
    cols[3].metric("Age", "unknown" if pd.isna(age) else age)
    cols[4].metric("Value", euro(reference.player_market_value))


def foot_message(foot_filter: str, reference: pd.Series) -> None:
    if foot_filter.startswith("applied"):
        st.info(f"Defender search: only players with the same preferred foot as {reference.player_name} "
                f"({reference.player_preferred_foot}; 'Both' counts as either foot, unknown foot is left out).")
    elif foot_filter.startswith("not applied"):
        st.warning(f"{reference.player_name}'s preferred foot is unknown, so defenders of every foot are shown.")
