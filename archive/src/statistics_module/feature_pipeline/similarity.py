"""Interactive manual console for audited scouting recommendations.

Run from ``statistics-module`` with::

    .venv/bin/python -m statistics_module.feature_pipeline.similarity

Percentiles are relative standing within the complete same-position cohort;
they are not probabilities of transfer success.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .scouting_search import (
    ScoutingSearchEngine,
    TraitRule,
    explain_similar_candidate,
    explain_trait_candidate,
    preset_rules,
)
from statistics_module.data_preparation.csv_data import CsvScoutingDataLoader
from statistics_module.data_preparation.output_paths import combined_directory
from .trait_catalogue import TRAITS_BY_KEY, TACTICAL_PRESETS


PROCESSED_DIRECTORY = combined_directory(CsvScoutingDataLoader().scouting_season_years)
POSITION_NAMES = {"G": "Goalkeeper", "D": "Defender", "M": "Midfielder", "F": "Attacker"}


def run_interactive_search(processed_directory: Path = PROCESSED_DIRECTORY) -> None:
    """Run the manual trait, similarity, inspection, and help workflows."""
    engine = ScoutingSearchEngine.from_directory(processed_directory)
    print(_startup_text(engine, processed_directory))
    while True:
        print(
            "\n1. Tactical trait search\n2. Similar-player search\n"
            "3. Inspect a player profile\n4. List and explain catalogue traits\n"
            "5. List tactical presets\n6. Inspect a team or position unit\n"
            "7. Explain scoring methodology\n8. Reload processed files\nq. Quit"
        )
        try:
            choice = input("Choose an option: ").strip().lower()
            if choice == "1":
                _trait_workflow(engine)
            elif choice == "2":
                _similarity_workflow(engine)
            elif choice == "3":
                _inspect_player(engine)
            elif choice == "4":
                _list_traits()
            elif choice == "5":
                _list_presets()
            elif choice == "6":
                _inspect_team(engine)
            elif choice == "7":
                print(_methodology_text())
            elif choice == "8":
                engine = ScoutingSearchEngine.from_directory(processed_directory)
                print(_startup_text(engine, processed_directory))
            elif choice in {"q", "quit", "exit"}:
                return
            else:
                print("Enter 1-8 or q.")
        except (EOFError, KeyboardInterrupt):
            print("\nSearch stopped.")
            return
        except ValueError as error:
            print(f"Search error: {error}")


def _trait_workflow(engine: ScoutingSearchEngine) -> None:
    position = _prompt_position()
    valid_presets = _presets_for_position(position)
    print("Presets valid for this position:")
    for index, name in enumerate(valid_presets, start=1):
        print(f"  {index}. {name}")
    selection = input("Preset number, or 'custom': ").strip().lower()
    if selection == "custom":
        rules = _prompt_custom_rules(position)
    else:
        if not selection.isdigit() or not 1 <= int(selection) <= len(valid_presets):
            raise ValueError("Select a displayed preset or enter custom")
        rules = preset_rules(valid_presets[int(selection) - 1])
        _print_rules(rules)
        if input("Replace these rules? [y/N]: ").strip().lower() == "y":
            rules = _prompt_custom_rules(position)

    filters = _prompt_filters()
    team_id, season = _prompt_team_target(engine, position)
    trait_weight, team_weight = (
        _prompt_weights("trait match", "team fit", 0.75, 0.25)
        if team_id is not None else (1.0, 0.0)
    )
    results = engine.trait_search(
        position,
        rules,
        filters=filters,
        target_team_id=team_id,
        target_season_year=season,
        trait_weight=trait_weight,
        team_weight=team_weight,
        limit=_prompt_int("Result limit", 30),
    )
    _print_results(results)
    selected = _choose_result(results)
    if selected is not None:
        full = _merge_result_with_profile(engine, selected)
        _print_explanation(explain_trait_candidate(full, rules))


def _similarity_workflow(engine: ScoutingSearchEngine) -> None:
    player_id = _select_player_id(engine.players, input("Reference player name or ID: ").strip())
    reference = engine.players[engine.players["player_id"].eq(player_id)].iloc[0]
    position = str(reference["player_position"])
    print(
        f"Reference: {reference['player_name']} ({POSITION_NAMES[position]}). "
        "Similarity compares playing style, not overall quality."
    )
    filters = _prompt_filters()
    team_id, season = _prompt_team_target(engine, position)
    similarity_weight, team_weight = (
        _prompt_weights("reference-player similarity", "team fit", 0.75, 0.25)
        if team_id is not None else (1.0, 0.0)
    )
    results = engine.similar_player_search(
        player_id,
        filters=filters,
        target_team_id=team_id,
        target_season_year=season,
        similarity_weight=similarity_weight,
        team_weight=team_weight,
        limit=_prompt_int("Result limit", 30),
    )
    _print_results(results)
    selected = _choose_result(results)
    if selected is not None:
        _print_explanation(
            explain_similar_candidate(_merge_result_with_profile(engine, selected), reference)
        )


def _prompt_custom_rules(position: str) -> list[TraitRule]:
    print(
        "Enter comma-separated trait:direction:weight rules. Directions: higher, "
        "lower, range. For range, add :low:high[:tolerance].\n"
        "Example: pass_accuracy:higher:2,defensive_errors_per90:lower:2,"
        "long_ball_share:range:1:40:60:20"
    )
    rules: list[TraitRule] = []
    for item in input("Rules: ").strip().split(","):
        parts = [part.strip() for part in item.split(":")]
        if len(parts) < 3:
            raise ValueError(f"Invalid rule: {item}")
        trait, direction, weight = parts[:3]
        definition = TRAITS_BY_KEY.get(trait)
        if definition is None or position not in definition.positions:
            raise ValueError(f"Trait {trait} is not available for {position}")
        if direction == "range":
            if len(parts) not in {5, 6}:
                raise ValueError(f"Range needs low and high trait levels: {item}")
            rules.append(TraitRule(
                trait, direction, float(weight), float(parts[3]), float(parts[4]),
                float(parts[5]) if len(parts) == 6 else 20.0,
            ))
        elif len(parts) == 3:
            rules.append(TraitRule(trait, direction, float(weight)))
        else:
            raise ValueError(f"Unexpected fields in rule: {item}")
    if not rules:
        raise ValueError("At least one rule is required")
    return rules


def _prompt_filters() -> dict[str, object]:
    print("Recruitment filters (Enter skips a filter):")
    minimum_minutes = input("  Minimum minutes [450]: ").strip()
    maximum_age = input("  Maximum age: ").strip()
    foot = input("  Preferred foot (left/right): ").strip()
    maximum_value = input("  Maximum market value: ").strip()
    competition = input("  Competition text: ").strip()
    filters: dict[str, object] = {
        "minimum_minutes": float(minimum_minutes) if minimum_minutes else 450,
    }
    if maximum_age:
        filters["maximum_age"] = float(maximum_age)
    if foot:
        filters["preferred_foot"] = foot
    if maximum_value:
        filters["maximum_market_value"] = float(maximum_value)
    if competition:
        filters["competitions"] = [competition]
    return filters


def _prompt_team_target(
    engine: ScoutingSearchEngine,
    position: str,
) -> tuple[int | None, int | None]:
    print("Team fit compares candidates with players used by teams that play similarly to yours.")
    query = input("Coach's team name (Enter skips team fit): ").strip()
    if not query:
        return None, None
    teams = engine.teams[
        engine.teams["player_position"].eq(position)
        & engine.teams["profile_available"].fillna(False)
    ]
    matches = teams[
        teams["team_name"].str.contains(query, case=False, na=False, regex=False)
    ]
    if matches.empty:
        raise ValueError(f"No available {POSITION_NAMES[position].lower()} unit for a team matching {query!r}")
    exact = matches[matches["team_name"].str.casefold().eq(query.casefold())]
    if not exact.empty:
        matches = exact
    options = (
        matches.sort_values("season_year", ascending=False)
        .drop_duplicates("team_id")
        .sort_values("team_name")
        .reset_index(drop=True)
    )
    if len(options) == 1:
        selected = options.iloc[0]
    else:
        print("Matching teams:")
        for number, row in options.iterrows():
            print(f"  {number + 1}. {row['team_name']}")
        choice = input("Choose a team number: ").strip()
        if not choice.isdigit() or not 1 <= int(choice) <= len(options):
            raise ValueError("Choose a number from the displayed teams")
        selected = options.iloc[int(choice) - 1]
    season = int(selected["season_year"])
    print(f"Using {selected['team_name']} ({season}-{season + 1}) for team fit.")
    return int(selected["team_id"]), season


def _prompt_weights(
    primary_label: str,
    team_label: str,
    default_primary: float,
    default_team: float,
) -> tuple[float, float]:
    primary = input(f"{primary_label} weight [{default_primary}]: ").strip()
    team = input(f"{team_label} weight [{default_team}]: ").strip()
    return float(primary) if primary else default_primary, float(team) if team else default_team


def _inspect_player(engine: ScoutingSearchEngine) -> None:
    player_id = _select_player_id(engine.players, input("Player name or ID: ").strip())
    row = engine.players[engine.players["player_id"].eq(player_id)].iloc[0]
    metadata = [
        "player_id", "player_name", "team_name", "player_position",
        "player_preferred_foot", "player_date_of_birth", "minutesPlayed",
        "appearances", "seasons_aggregated", "teams_represented",
    ]
    print(row[[column for column in metadata if column in row]].to_string())
    levels = row[[column for column in row.index if column.startswith("trait_level_")]].dropna()
    print("\nHighest position-relative trait levels:")
    print(levels.sort_values(ascending=False).head(15).to_string())


def _list_traits() -> None:
    position = input("Position filter G/D/M/F (Enter for all): ").strip().upper()
    for trait in TRAITS_BY_KEY.values():
        if position and position not in trait.positions:
            continue
        print(
            f"\n{trait.key} — {trait.label}\n"
            f"  category={trait.category}, kind={trait.kind}, "
            f"direction={trait.default_direction}, positions={','.join(trait.positions)}\n"
            f"  sources={','.join(trait.raw_sources)}, sample={trait.sample_column}, "
            f"minimum={trait.minimum_opportunities:g}\n"
            f"  warning={trait.warning or 'None'}"
        )


def _list_presets() -> None:
    for name in TACTICAL_PRESETS:
        print(f"\n{name}")
        _print_rules(preset_rules(name))


def _inspect_team(engine: ScoutingSearchEngine) -> None:
    query = input("Team name or ID: ").strip()
    matches = (
        engine.teams[engine.teams["team_id"].eq(int(query))]
        if query.isdigit()
        else engine.teams[engine.teams["team_name"].str.contains(query, case=False, na=False)]
    )
    if matches.empty:
        raise ValueError("No team profile matched")
    columns = [
        "season_year", "team_id", "team_name", "player_position",
        "player_count", "total_minutes", "profile_available", "rate_basis",
    ]
    print(matches[[column for column in columns if column in matches]].to_string(index=False))


def _merge_result_with_profile(
    engine: ScoutingSearchEngine,
    selected: pd.Series,
) -> pd.Series:
    full = engine.players[engine.players["player_id"].eq(selected["player_id"])].iloc[0].copy()
    for column in selected.index:
        full[column] = selected[column]
    return full


def _choose_result(results: pd.DataFrame) -> pd.Series | None:
    if results.empty:
        return None
    value = input("Player ID to explain (Enter returns): ").strip()
    if not value:
        return None
    if not value.isdigit():
        raise ValueError("Player ID must be an integer")
    matches = results[results["player_id"].eq(int(value))]
    if matches.empty:
        raise ValueError("Select a player ID from the displayed results")
    return matches.iloc[0]


def _print_results(results: pd.DataFrame) -> None:
    if results.empty:
        print("No players passed the selected rules and filters.")
        return
    columns = [
        "player_id", "player_name", "team_name", "player_position",
        "player_date_of_birth", "player_preferred_foot", "minutesPlayed",
        "trait_match_score", "player_similarity_cosine",
        "player_similarity_percentile", "team_fit_cosine",
        "team_fit_percentile", "overall_score",
    ]
    display = results[[column for column in columns if column in results]].copy()
    display.index = display.index + 1
    print(display.to_string(float_format=lambda value: f"{value:.3f}"))


def _print_explanation(explanation: dict[str, list[str] | str]) -> None:
    for heading in ["strengths", "trade_offs", "takeaway", "warnings"]:
        print(f"\n{heading.replace('_', ' ').title()}:")
        value = explanation[heading]
        if isinstance(value, list):
            for item in value or ["None"]:
                print(f"- {item}")
        else:
            print(value)


def _select_player_id(dataframe: pd.DataFrame, query: str) -> int:
    if query.isdigit() and dataframe["player_id"].eq(int(query)).any():
        return int(query)
    matches = dataframe[dataframe["player_name"].str.contains(query, case=False, na=False)]
    if matches.empty:
        raise ValueError(f"No player name contains {query!r}")
    choices = matches[["player_id", "player_name", "team_name", "player_position"]].drop_duplicates()
    if len(choices) == 1:
        return int(choices.iloc[0]["player_id"])
    print(choices.head(30).to_string(index=False))
    selected = input("Select player_id: ").strip()
    if not selected.isdigit() or not choices["player_id"].eq(int(selected)).any():
        raise ValueError("Select one of the displayed player IDs")
    return int(selected)


def _presets_for_position(position: str) -> list[str]:
    return [
        name for name, rules in TACTICAL_PRESETS.items()
        if all(position in TRAITS_BY_KEY[trait].positions for trait in rules)
    ]


def _print_rules(rules: list[TraitRule]) -> None:
    for rule in rules:
        detail = f", target={rule.target_low:g}-{rule.target_high:g}" if rule.direction == "range" else ""
        print(f"  - {rule.trait}: {rule.direction}, weight={rule.weight:g}{detail}")


def _prompt_position() -> str:
    position = input("Position (G/D/M/F): ").strip().upper()
    if position not in POSITION_NAMES:
        raise ValueError("Position must be G, D, M, or F")
    return position


def _prompt_int(label: str, default: int) -> int:
    value = input(f"{label} [{default}]: ").strip()
    return int(value) if value else default


def _startup_text(engine: ScoutingSearchEngine, directory: Path) -> str:
    return (
        f"Loaded {len(engine.players):,} player profiles, "
        f"{len(engine.season_players):,} player-team-season profiles, and "
        f"{len(engine.teams):,} team scopes from {directory}.\n"
        "Trait levels are position-relative. Similarity uses style-only cosine. "
        "Displayed percentiles are cohort rankings, not success probabilities."
    )


def _methodology_text() -> str:
    return """
TACTICAL TRAITS
  higher: match = trait level
  lower:  match = 100 - trait level
  total:  weighted mean of rule matches

SIMILAR PLAYER
  cosine = dot product of normalized same-position style embeddings
  percentile = cosine standing within the full same-position cohort

TEAM FIT
  Find 15 similar same-position team units, select relevant high-minute players,
  build a player-style archetype, and rank candidate cosine to that archetype.

OVERALL
  Default = 75% primary objective + 25% team fit. Manager weights are normalized.
  If team fit is unavailable, the primary score becomes the complete score.
""".strip()


if __name__ == "__main__":
    run_interactive_search()
