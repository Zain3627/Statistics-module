"""Deterministic text for each ranked player and once-per-search notes.

Per player: strengths, weak points, hidden risks, warnings, team style card and team notes.
Rules are agreed in the README "Trait search (v2)" section.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from statistics_module.search.catalogue import (
    ALL_BY_KEY, ELITE, EXTRA_RISKS, HIDDEN_RISK_PERCENTILE, LINK_RHO, LOW_MINUTES, LOW_SAMPLE_ATTEMPTS,
    OTHER_ELITE, OTHER_VERY_WEAK, OUTPERFORM_GAP, POSITION_NAMES, SAMPLE_WORDS, SEARCHABLE_BY_KEY, STRONG,
    TEAM_EXTREME, TEAM_STYLES, WEAK, WEAKEST_GAP, format_value, is_ratio, is_style,
)


@dataclass
class SearchContext:
    """Per-search, per-position data shared by every player's insights."""

    position: str
    view: str
    risks: dict[str, pd.Series] = field(default_factory=dict)        # existing risk -> "worse than %"
    extra: dict[str, pd.Series] = field(default_factory=dict)        # extra risk -> "worse than %"
    # unchosen directional trait -> (share strictly below, share at or below)
    others: dict[str, tuple[pd.Series, pd.Series]] = field(default_factory=dict)
    links: dict[str, dict[str, float]] = field(default_factory=dict)  # trait -> style -> rho


def _group(position: str, view: str) -> str:
    return POSITION_NAMES[position] + (" in his league" if view == "own" else "")


def _comparison(trait_key: str, direction: str) -> str:
    if is_style(SEARCHABLE_BY_KEY[trait_key]):
        return "higher than" if direction == "higher" else "lower than"
    return "better than"


def _count(row: pd.Series, column: str) -> float:
    value = pd.to_numeric(row.get(column), errors="coerce")
    return float(value) * float(row.minutesPlayed) / 90 if pd.notna(value) else float("nan")


def _raw(row: pd.Series, key: str) -> float:
    return float(pd.to_numeric(row.get(f"raw_{key}"), errors="coerce"))


def player_insights(row: pd.Series, breakdown: list[dict[str, Any]], resolved: list,
                    context: SearchContext) -> dict[str, Any]:
    position, view = context.position, context.view
    group = _group(position, view)
    pct_key = "pct_league" if view == "own" else "pct_all"
    chosen = {rule.trait for rule, _ in resolved}

    strengths, weak_points = _chosen_traits(breakdown, pct_key, group)
    other_strengths, other_weak = _other_traits(row, context, chosen, group)
    strengths += other_strengths
    weak_points += other_weak
    output_warnings: list[str] = []
    if position != "G":
        _expected_output(row, strengths, weak_points, output_warnings)

    team_style = {style.label: (None if pd.isna(row.get(f"team_style_{style.key}"))
                                else int(round(row[f"team_style_{style.key}"]))) for style in TEAM_STYLES}
    return dict(
        strengths=strengths, weak_points=weak_points, hidden_risks=_hidden_risks(row, context, group),
        warnings=_warnings(row, breakdown, chosen, context) + output_warnings,
        team_style=team_style, team_notes=_team_notes(row, breakdown, pct_key, context),
    )


def _chosen_traits(breakdown: list[dict[str, Any]], pct_key: str, group: str) -> tuple[list[str], list[str]]:
    def line(prefix: str, item: dict[str, Any], only: bool = False) -> str:
        return (f"{prefix} – {item['label']}: {item['value_text']}, {'only ' if only else ''}"
                f"{_comparison(item['trait'], item['direction'])} {int(item[pct_key])}% of {group}.")

    ordered = sorted(breakdown, key=lambda item: item[pct_key], reverse=True)
    strengths = [line("Elite" if item[pct_key] >= ELITE else "Strong", item)
                 for item in ordered if item[pct_key] >= STRONG]
    below = [item for item in reversed(ordered) if item[pct_key] < WEAK]
    weak_points = [line("Below average", item, only=True) for item in below]
    if len(ordered) >= 2:
        lowest, best = ordered[-1], ordered[0]
        if lowest not in below and best[pct_key] - lowest[pct_key] >= WEAKEST_GAP:
            weak_points.append(line("Weakest of your chosen traits", lowest))
    return strengths, weak_points


def _other_traits(row: pd.Series, context: SearchContext, chosen: set[str], group: str) -> tuple[list, list]:
    strong, weak = [], []
    for key, (below, at_or_below) in context.others.items():
        if key in chosen:
            continue
        value, tied = below.get(row.name), at_or_below.get(row.name)
        if value is None or pd.isna(value):
            continue
        trait = SEARCHABLE_BY_KEY[key]
        text = f"{trait.label}: {format_value(trait, _raw(row, key))}"
        if value >= OTHER_ELITE:
            strong.append((value, f"Elite (not in your search) – {text}, better than {int(value)}% of {group}."))
        elif tied <= OTHER_VERY_WEAK:  # ties count, so a shared zero is never "very weak"
            weak.append((value, f"Very weak (not in your search) – {text}, better than only {int(value)}% of {group}."))
    return ([t for _, t in sorted(strong, key=lambda x: x[0], reverse=True)],
            [t for _, t in sorted(weak, key=lambda x: x[0])])


def _expected_output(row: pd.Series, strengths: list, weak_points: list, warnings: list) -> None:
    """Goals vs xG and assists vs xA over the season (outfield players, always shown)."""
    goals, xg = _count(row, "raw_goals_per90"), _count(row, "raw_expected_goals_per90")
    if pd.notna(goals) and pd.notna(xg):
        gap = goals - xg
        if gap >= OUTPERFORM_GAP:
            strengths.append(f"Scores more than his chances suggest: {goals:.0f} goals from {xg:.1f} xG (+{gap:.1f}).")
        elif gap <= -OUTPERFORM_GAP:
            weak_points.append(f"Scores fewer than his chances suggest: {goals:.0f} goals from {xg:.1f} xG ({gap:.1f}).")
    assists, xa = _count(row, "raw_assists_per90"), _count(row, "raw_expected_assists_per90")
    if pd.notna(assists) and pd.notna(xa):
        if xa - assists >= OUTPERFORM_GAP:
            strengths.append(f"Creates good chances that teammates didn't finish: {assists:.0f} assists "
                             f"from {xa:.1f} xA.")
        elif assists - xa >= OUTPERFORM_GAP:
            warnings.append(f"Assists flattered by teammates' finishing: {assists:.0f} assists from {xa:.1f} xA.")


def _extra_text(row: pd.Series, risk, worse: float, group: str) -> str:
    value = float(row[f"extra_{risk.key}"])
    if risk.kind == "count":
        return f"{risk.label}: {value * row.minutesPlayed / 90:.0f} this season, more than {int(worse)}% of {group}."
    if risk.kind == "per90":
        return f"{risk.label}: {value:.2f} per 90, more than {int(worse)}% of {group}."
    if risk.kind == "share":
        return f"Played only {100 * value:.0f}% of his team's minutes, fewer than {int(worse)}% of {group}."
    return (f"Started only {int(row.matchesStarted)} of {int(row.appearances)} appearances, "
            f"fewer than {int(worse)}% of {group}.")


def _flagged_extra(row: pd.Series, context: SearchContext, section: str) -> list[tuple[float, str]]:
    found = []
    for risk in EXTRA_RISKS:
        if risk.section != section or risk.key not in context.extra:
            continue
        worse = context.extra[risk.key].get(row.name)
        if worse is not None and pd.notna(worse) and worse >= HIDDEN_RISK_PERCENTILE:
            found.append((worse, _extra_text(row, risk, worse, POSITION_NAMES[context.position])))
    return found


def _hidden_risks(row: pd.Series, context: SearchContext, group: str) -> list[str]:
    found = []
    for key, pct in context.risks.items():
        worse = pct.get(row.name)
        if worse is not None and pd.notna(worse) and worse >= HIDDEN_RISK_PERCENTILE:
            trait = ALL_BY_KEY[key]
            found.append((worse, f"{trait.label}: {format_value(trait, _raw(row, key))}, more than "
                                 f"{int(worse)}% of {group}."))
    found += _flagged_extra(row, context, "hidden_risks")
    return [text for _, text in sorted(found, key=lambda item: item[0], reverse=True)]


def _warnings(row: pd.Series, breakdown: list[dict[str, Any]], chosen: set[str], context: SearchContext) -> list[str]:
    warnings = []
    if row.minutesPlayed < LOW_MINUTES:
        warnings.append(f"Only {int(row.minutesPlayed)} minutes played: a small sample.")
    warnings += [text for _, text in _flagged_extra(row, context, "warnings")]
    for item in breakdown:
        trait = SEARCHABLE_BY_KEY[item["trait"]]
        if is_ratio(trait) and item["attempts"] is not None and item["attempts"] < LOW_SAMPLE_ATTEMPTS:
            word = SAMPLE_WORDS.get(trait.sample_column, trait.sample_column)
            warnings.append(f"{trait.label} is based on only {item['attempts']} {word}: this percentage is unreliable.")
    if "dribbled_past_per90" in chosen:
        item = next(item for item in breakdown if item["trait"] == "dribbled_past_per90")
        tackles_level = pd.to_numeric(row.get("trait_level_tackles_per90"), errors="coerce")
        if item["score"] >= 70 and pd.notna(tackles_level) and tackles_level < 30:
            warnings.append(f"Rarely dribbled past, but also rarely tackles ({row.raw_tackles_per90:.2f} tackles per 90).")
    return warnings


def _team_notes(row: pd.Series, breakdown: list[dict[str, Any]], pct_key: str, context: SearchContext) -> list[str]:
    """'May be boosted' / 'achieved even though' notes from learned trait–team style links (one line each)."""
    notes = []
    for item in breakdown:
        if item[pct_key] < STRONG:
            continue
        boosted, despite = [], []
        for style in TEAM_STYLES:
            rho = context.links.get(item["trait"], {}).get(style.key)
            team_pct = row.get(f"team_style_{style.key}")
            if rho is None or abs(rho) < LINK_RHO or team_pct is None or pd.isna(team_pct):
                continue
            if team_pct >= 100 - TEAM_EXTREME:
                team_side, phrase = 1, style.high
            elif team_pct <= TEAM_EXTREME:
                team_side, phrase = -1, style.low
            else:
                continue
            effect = (1 if rho > 0 else -1) * team_side * (1 if item["direction"] == "higher" else -1)
            (boosted if effect > 0 else despite).append(f"{phrase} ({style.label.lower()} {team_pct:.0f}/100)")
        if boosted:
            notes.append(f"{item['label']} may be boosted: {row.team_name} " + ", ".join(boosted)
                         + f" in {row.competition}.")
        if despite:
            notes.append(f"{item['label']} achieved even though {row.team_name} " + ", ".join(despite)
                         + f" in {row.competition}: may be underrated.")
    return notes


def search_notes(position: str, rules: list, flat_traits: list[str], view: str) -> list[str]:
    notes = []
    if flat_traits:
        labels = ", ".join(SEARCHABLE_BY_KEY[key].label for key in flat_traits)
        notes.append(f"Rare event for {POSITION_NAMES[position]}: {labels}. Most players have none, so these "
                     "traits are scored by rank of the actual count (small numbers).")
    for rule in rules:
        trait = SEARCHABLE_BY_KEY[rule.trait]
        if trait.warning:
            notes.append(f"{trait.label}: {trait.warning}")
    if view == "own" and position == "G":
        notes.append("Own-league view for goalkeepers compares only 23–33 keepers per league.")
    notes.append("Limitations: season totals only, with no event locations or match context.")
    if view == "all":
        notes.append("All-league view: levels are not adjusted for league strength.")
    if position == "G":
        notes.append("Save rates do not account for how difficult the shots were (no goals-prevented data).")
    return notes
