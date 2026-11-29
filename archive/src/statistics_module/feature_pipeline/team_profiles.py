"""Build interpretable whole-team and position-unit style profiles.

The profiles in this module describe *how* a team plays, not whether that
style is good.  Every raw dimension is therefore retained alongside a robust
z-score and a 0-100 style score.  A score above 50 means that the behaviour is
more prominent than it is for the median team in the same season and profile
cohort; it is not a quality rating.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .trait_catalogue import TRAIT_DEFINITIONS


KNOWN_POSITIONS = ("G", "D", "M", "F")

# This registry is intended to be shared with the recommendation and UI layers.
# ``kind=style`` measures behaviour or usage. ``kind=execution`` measures how
# successfully that behaviour was performed and should not be interpreted as
# tactical preference on its own.
DIMENSION_METADATA: dict[str, dict[str, str]] = {
    "passes_per90": {"group": "possession", "kind": "style"},
    "touches_per90": {"group": "possession", "kind": "style"},
    "passes_per_touch": {"group": "possession", "kind": "style"},
    "own_half_pass_share": {"group": "possession", "kind": "style"},
    "own_half_passes_per90": {"group": "possession", "kind": "style"},
    "opposition_half_pass_share": {"group": "progression", "kind": "style"},
    "opposition_half_passes_per90": {"group": "progression", "kind": "style"},
    "final_third_passes_per90": {"group": "progression", "kind": "style"},
    "final_third_pass_share": {"group": "progression", "kind": "style"},
    "progressive_passing_per90": {"group": "progression", "kind": "style"},
    "pass_accuracy": {"group": "possession", "kind": "execution"},
    "long_ball_share": {"group": "directness", "kind": "style"},
    "long_balls_per90": {"group": "directness", "kind": "style"},
    "long_ball_accuracy": {"group": "directness", "kind": "execution"},
    "chipped_pass_share": {"group": "directness", "kind": "style"},
    "chipped_passes_per90": {"group": "directness", "kind": "style"},
    "chipped_pass_accuracy": {"group": "directness", "kind": "execution"},
    "direct_pass_share": {"group": "directness", "kind": "style"},
    "crossing_share": {"group": "width", "kind": "style"},
    "crosses_per90": {"group": "width", "kind": "style"},
    "accurate_crosses_per90": {"group": "width", "kind": "execution"},
    "cross_to_shot_ratio": {"group": "width", "kind": "style"},
    "cross_accuracy": {"group": "width", "kind": "execution"},
    "key_passes_per90": {"group": "creation", "kind": "style"},
    "shot_assists_per90": {"group": "creation", "kind": "style"},
    "big_chances_created_per90": {"group": "creation", "kind": "style"},
    "pass_to_assist_per90": {"group": "creation", "kind": "execution"},
    "assists_per90": {"group": "creation", "kind": "execution"},
    "big_chance_creation_rate": {"group": "creation", "kind": "execution"},
    "creation_intensity_per90": {"group": "creation", "kind": "style"},
    "dribble_attempts_per90": {"group": "carrying", "kind": "style"},
    "successful_dribbles_per90": {"group": "carrying", "kind": "execution"},
    "dribble_reliance": {"group": "carrying", "kind": "style"},
    "dribble_success": {"group": "carrying", "kind": "execution"},
    "transition_carrying_per90": {"group": "carrying", "kind": "style"},
    "possession_losses_per90": {"group": "security", "kind": "style"},
    "dispossessed_per90": {"group": "security", "kind": "execution"},
    "ball_security": {"group": "security", "kind": "execution"},
    "fouls_won_per90": {"group": "carrying", "kind": "style"},
    "pressure_events_per90": {"group": "carrying", "kind": "style"},
    "shots_per90": {"group": "attacking", "kind": "style"},
    "shots_on_target_per90": {"group": "attacking", "kind": "execution"},
    "shot_accuracy": {"group": "attacking", "kind": "execution"},
    "goals_per90": {"group": "attacking", "kind": "execution"},
    "non_penalty_goals_per90": {"group": "attacking", "kind": "execution"},
    "goal_conversion": {"group": "attacking", "kind": "execution"},
    "inside_box_shots_per90": {"group": "attacking", "kind": "style"},
    "outside_box_shots_per90": {"group": "attacking", "kind": "style"},
    "box_shot_share": {"group": "attacking", "kind": "style"},
    "outside_shot_share": {"group": "attacking", "kind": "style"},
    "headed_goals_per90": {"group": "aerial", "kind": "style"},
    "headed_goal_share": {"group": "aerial", "kind": "style"},
    "left_foot_goal_share": {"group": "attacking", "kind": "style"},
    "right_foot_goal_share": {"group": "attacking", "kind": "style"},
    "goal_assist_balance": {"group": "attacking", "kind": "style"},
    "big_chances_missed_per90": {"group": "attacking", "kind": "execution"},
    "set_piece_shots_per90": {"group": "set_piece", "kind": "style"},
    "set_piece_shot_share": {"group": "set_piece", "kind": "style"},
    "penalties_won_per90": {"group": "set_piece", "kind": "style"},
    "penalty_goal_share": {"group": "set_piece", "kind": "style"},
    "attacking_involvement_per90": {"group": "attacking", "kind": "style"},
    "pressing_intensity_per90": {"group": "pressing", "kind": "style"},
    "attacking_third_recoveries_per90": {"group": "pressing", "kind": "style"},
    "counterpressing_response": {"group": "pressing", "kind": "style"},
    "high_recovery_share": {"group": "pressing", "kind": "style"},
    "tackles_per90": {"group": "defending", "kind": "style"},
    "interceptions_per90": {"group": "defending", "kind": "style"},
    "ball_recoveries_per90": {"group": "defending", "kind": "style"},
    "defensive_activity_per90": {"group": "defending", "kind": "style"},
    "interception_share": {"group": "defending", "kind": "style"},
    "clearance_reliance": {"group": "defending", "kind": "style"},
    "clearances_per90": {"group": "defending", "kind": "style"},
    "blocks_per90": {"group": "defending", "kind": "style"},
    "tackle_success": {"group": "defending", "kind": "execution"},
    "dribbled_past_per90": {"group": "defending", "kind": "execution"},
    "defensive_errors_per90": {"group": "defending", "kind": "execution"},
    "duels_per90": {"group": "duels", "kind": "style"},
    "duel_win_rate": {"group": "duels", "kind": "execution"},
    "ground_duels_per90": {"group": "duels", "kind": "style"},
    "ground_duel_reliance": {"group": "duels", "kind": "style"},
    "ground_duel_win_rate": {"group": "duels", "kind": "execution"},
    "aerial_duels_per90": {"group": "aerial", "kind": "style"},
    "aerial_reliance": {"group": "aerial", "kind": "style"},
    "aerial_duel_win_rate": {"group": "aerial", "kind": "execution"},
    "fouls_per90": {"group": "aggression", "kind": "style"},
    "cards_per90": {"group": "aggression", "kind": "execution"},
    "yellow_cards_per90": {"group": "aggression", "kind": "execution"},
    "red_cards_per90": {"group": "aggression", "kind": "execution"},
    "aggression_index_per90": {"group": "aggression", "kind": "style"},
    "offsides_per90": {"group": "movement", "kind": "style"},
    "goalkeeper_action_volume_per90": {"group": "goalkeeping", "kind": "style"},
    "saves_per90": {"group": "goalkeeping", "kind": "style"},
    "goals_conceded_per90": {"group": "goalkeeping", "kind": "execution"},
    "goal_kicks_per90": {"group": "goalkeeping", "kind": "style"},
    "high_claims_per90": {"group": "goalkeeping", "kind": "style"},
    "crosses_not_claimed_per90": {"group": "goalkeeping", "kind": "execution"},
    "claim_control_rate": {"group": "goalkeeping", "kind": "execution"},
    "punch_tendency": {"group": "goalkeeping", "kind": "style"},
    "caught_save_share": {"group": "goalkeeping", "kind": "style"},
    "parried_save_share": {"group": "goalkeeping", "kind": "style"},
    "inside_box_save_share": {"group": "goalkeeping", "kind": "style"},
    "sweeper_actions_per90": {"group": "goalkeeping", "kind": "style"},
    "sweeper_tendency": {"group": "goalkeeping", "kind": "style"},
    "sweeper_success": {"group": "goalkeeping", "kind": "execution"},
    "save_percentage": {"group": "goalkeeping", "kind": "execution"},
    "penalties_faced_per90": {"group": "goalkeeping", "kind": "style"},
    "penalty_save_rate": {"group": "goalkeeping", "kind": "execution"},
}

_AUDITED_TEAM_DIMENSIONS = {
    trait.team_dimension
    for trait in TRAIT_DEFINITIONS
    if trait.team_dimension
}
DIMENSION_METADATA = {
    dimension: metadata
    for dimension, metadata in DIMENSION_METADATA.items()
    if dimension in _AUDITED_TEAM_DIMENSIONS
}

STYLE_DIMENSION_COLUMNS = list(DIMENSION_METADATA)
TEAM_STYLE_EMBEDDING_DIMENSIONS = [
    dimension
    for dimension, metadata in DIMENSION_METADATA.items()
    if metadata["kind"] == "style"
]


def build_team_style_profiles(
    dataframes: list[pd.DataFrame],
    player_metadata: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return season-level whole-team and position-unit profiles.

    Statistical ``team_id`` and ``team_name`` values are deliberately retained
    rather than replaced with current metadata. This prevents a transferred
    player from being assigned retroactively to their current club. Player
    metadata is used only to attach the broad position (G, D, M, or F).

    Args:
        dataframes: Competition-season frames returned by ``CsvScoutingDataLoader``.
        player_metadata: Current player metadata containing ``player_id`` and
            ``player_position``.

    Returns:
        A pair ``(team_profiles, position_profiles)``. Raw dimensions are
        accompanied by ``robust_*`` and ``score_*`` columns.
    """
    if not dataframes:
        return pd.DataFrame(), pd.DataFrame()
    _validate_player_metadata(player_metadata)

    source = pd.concat(dataframes, ignore_index=True)
    required = {"player_id", "team_id", "team_name", "season_year", "competition"}
    missing = sorted(required - set(source.columns))
    if missing:
        raise ValueError(f"Team profile source is missing columns: {missing}")

    positions = player_metadata[["player_id", "player_position"]].rename(
        columns={"player_position": "_metadata_position"}
    )
    source = source.merge(
        positions,
        on="player_id",
        how="left",
        validate="many_to_one",
    )
    if "player_position" in source:
        player_positions = source["player_position"].combine_first(
            source["_metadata_position"]
        )
        source = source.drop(columns=["player_position", "_metadata_position"])
    else:
        player_positions = source.pop("_metadata_position")
    source = pd.concat(
        [source, player_positions.rename("player_position")],
        axis="columns",
    )
    source = source[source["team_id"].notna()].copy()

    team_profiles = _aggregate_profiles(source, position_profiles=False)
    positioned_source = source[source["player_position"].isin(KNOWN_POSITIONS)]
    position_profiles = _aggregate_profiles(positioned_source, position_profiles=True)
    position_profiles = _complete_position_grid(team_profiles, position_profiles)

    team_profiles = _add_robust_scores(team_profiles, ["season_year"])
    position_profiles = _add_robust_scores(
        position_profiles,
        ["season_year", "player_position"],
    )
    team_profiles = _add_style_embeddings(team_profiles)
    position_profiles = _add_style_embeddings(position_profiles)
    return team_profiles, position_profiles


def _complete_position_grid(
    team_profiles: pd.DataFrame,
    position_profiles: pd.DataFrame,
) -> pd.DataFrame:
    """Guarantee one G, D, M, and F row for every team-season.

    Some historical players do not exist in the current squad metadata, so
    their position cannot be recovered safely. Missing team-position rows are
    retained explicitly with no invented dimensions and zero data confidence.
    """
    team_keys = team_profiles[
        ["season_year", "team_id", "team_name", "competition"]
    ].drop_duplicates(["season_year", "team_id"])
    positions = pd.DataFrame({"player_position": KNOWN_POSITIONS})
    grid = team_keys.merge(positions, how="cross")

    value_columns = [
        column
        for column in position_profiles.columns
        if column not in {"team_name", "competition"}
    ]
    complete = grid.merge(
        position_profiles[value_columns],
        on=["season_year", "team_id", "player_position"],
        how="left",
        validate="one_to_one",
    )
    empty_columns = [
        "player_count",
        "source_row_count",
        "total_minutes",
        "dimension_completeness",
        "data_confidence",
    ]
    complete[empty_columns] = complete[empty_columns].fillna(0)
    complete["profile_available"] = complete["profile_available"].fillna(False).astype(bool)
    return complete.sort_values(
        ["season_year", "team_name", "player_position"],
        kind="stable",
    ).reset_index(drop=True)


def _aggregate_profiles(
    source: pd.DataFrame,
    *,
    position_profiles: bool,
) -> pd.DataFrame:
    """Aggregate source totals and calculate profile dimensions."""
    group_columns = ["season_year", "team_id"]
    if position_profiles:
        group_columns.append("player_position")

    grouped = source.groupby(group_columns, sort=True, dropna=False)
    metadata = grouped.agg(
        team_name=("team_name", "last"),
        player_count=("player_id", "nunique"),
        source_row_count=("player_id", "size"),
        competition=("competition", _join_unique_values),
    )

    numeric_columns = sorted(
        set(_required_source_columns()) & set(source.select_dtypes(include="number").columns)
    )
    totals = grouped[numeric_columns].sum(min_count=1)
    aggregated = metadata.join(totals).reset_index()
    if not position_profiles:
        aggregated.insert(2, "player_position", "ALL")

    dimensions = _calculate_dimensions(aggregated)[STYLE_DIMENSION_COLUMNS]
    profiles = pd.concat([aggregated[_profile_metadata_columns()], dimensions], axis="columns")
    profiles = profiles.rename(columns={"minutesPlayed": "total_minutes"})
    profiles["dimension_completeness"] = profiles[STYLE_DIMENSION_COLUMNS].notna().mean(
        axis="columns"
    )
    expected_minutes = np.where(
        profiles["player_position"].eq("ALL"),
        25_000.0,
        4_500.0,
    )
    minutes_confidence = (profiles["total_minutes"] / expected_minutes).clip(0, 1)
    profiles["data_confidence"] = (
        100 * minutes_confidence * profiles["dimension_completeness"]
    )
    profiles["profile_available"] = True
    return profiles.sort_values(
        ["season_year", "team_name", "player_position"],
        kind="stable",
    ).reset_index(drop=True)


def _calculate_dimensions(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate style and execution dimensions from aggregated source totals."""
    minutes = _column(data, "minutesPlayed")
    total_passes = _column(data, "totalPasses")
    touches = _column(data, "touches")
    shots = _column(data, "totalShots")
    goals = _column(data, "goals")
    assists = _column(data, "assists")
    contests = _column(data, "totalContest")
    losses = _column(data, "possessionLost")
    tackles = _column(data, "tackles")
    interceptions = _column(data, "interceptions")
    clearances = _column(data, "clearances")
    recoveries = _column(data, "ballRecovery")
    total_duels = _column(data, "totalDuelsWon") + _column(data, "duelLost")
    aerial_duels = _column(data, "aerialDuelsWon") + _column(data, "aerialLost")
    ground_duels_lost = (
        _column(data, "duelLost") - _column(data, "aerialLost")
    ).clip(lower=0)
    ground_duels = _column(data, "groundDuelsWon") + ground_duels_lost
    # ``blockedShots`` is an attacking shot outcome and one of the components
    # of totalShots. Only ``outfielderBlocks`` is a defensive block.
    blocks = _column(data, "outfielderBlocks")
    creation = (
        _column(data, "keyPasses")
        + _column(data, "totalAttemptAssist")
        + _column(data, "bigChancesCreated")
    )
    defensive_actions = tackles + interceptions + clearances + recoveries
    goalkeeper_actions = (
        _column(data, "saves")
        + _column(data, "goalsConceded")
        + _column(data, "highClaims")
        + _column(data, "punches")
        + _column(data, "runsOut")
    )

    dimensions: dict[str, pd.Series] = {
        "passes_per90": _per90(total_passes, minutes),
        "touches_per90": _per90(touches, minutes),
        "passes_per_touch": _divide(total_passes, touches),
        "own_half_pass_share": _divide(_column(data, "totalOwnHalfPasses"), total_passes),
        "own_half_passes_per90": _per90(_column(data, "totalOwnHalfPasses"), minutes),
        "opposition_half_pass_share": _divide(
            _column(data, "totalOppositionHalfPasses"), total_passes
        ),
        "opposition_half_passes_per90": _per90(
            _column(data, "totalOppositionHalfPasses"), minutes
        ),
        "final_third_passes_per90": _per90(
            _column(data, "accurateFinalThirdPasses"), minutes
        ),
        "final_third_pass_share": _divide(
            _column(data, "accurateFinalThirdPasses"), total_passes
        ),
        "progressive_passing_per90": _per90(
            _column(data, "accurateOppositionHalfPasses")
            + _column(data, "accurateFinalThirdPasses"),
            minutes,
        ),
        "pass_accuracy": _divide(_column(data, "accuratePasses"), total_passes),
        "long_ball_share": _divide(_column(data, "totalLongBalls"), total_passes),
        "long_balls_per90": _per90(_column(data, "totalLongBalls"), minutes),
        "long_ball_accuracy": _divide(
            _column(data, "accurateLongBalls"), _column(data, "totalLongBalls")
        ),
        "chipped_pass_share": _divide(_column(data, "totalChippedPasses"), total_passes),
        "chipped_passes_per90": _per90(_column(data, "totalChippedPasses"), minutes),
        "chipped_pass_accuracy": _divide(
            _column(data, "accurateChippedPasses"), _column(data, "totalChippedPasses")
        ),
        "direct_pass_share": _divide(
            _column(data, "totalLongBalls") + _column(data, "totalChippedPasses"),
            total_passes,
        ),
        "crossing_share": _divide(_column(data, "totalCross"), total_passes),
        "crosses_per90": _per90(_column(data, "totalCross"), minutes),
        "accurate_crosses_per90": _per90(_column(data, "accurateCrosses"), minutes),
        "cross_to_shot_ratio": _divide(_column(data, "totalCross"), shots),
        "cross_accuracy": _divide(_column(data, "accurateCrosses"), _column(data, "totalCross")),
        "key_passes_per90": _per90(_column(data, "keyPasses"), minutes),
        "shot_assists_per90": _per90(_column(data, "totalAttemptAssist"), minutes),
        "big_chances_created_per90": _per90(
            _column(data, "bigChancesCreated"), minutes
        ),
        "pass_to_assist_per90": _per90(_column(data, "passToAssist"), minutes),
        "assists_per90": _per90(assists, minutes),
        "big_chance_creation_rate": _divide(
            _column(data, "bigChancesCreated"), _column(data, "totalAttemptAssist")
        ),
        "creation_intensity_per90": _per90(creation, minutes),
        "dribble_attempts_per90": _per90(contests, minutes),
        "successful_dribbles_per90": _per90(
            _column(data, "successfulDribbles"), minutes
        ),
        "dribble_reliance": _divide(contests, touches),
        "dribble_success": _divide(_column(data, "successfulDribbles"), contests),
        "transition_carrying_per90": _per90(
            _column(data, "successfulDribbles") + _column(data, "wasFouled"),
            minutes,
        ),
        "possession_losses_per90": _per90(losses, minutes),
        "dispossessed_per90": _per90(_column(data, "dispossessed"), minutes),
        "ball_security": 1 - _divide(losses, touches),
        "fouls_won_per90": _per90(_column(data, "wasFouled"), minutes),
        "pressure_events_per90": _per90(
            _column(data, "wasFouled") + _column(data, "dispossessed"), minutes
        ),
        "shots_per90": _per90(shots, minutes),
        "shots_on_target_per90": _per90(_column(data, "shotsOnTarget"), minutes),
        "shot_accuracy": _divide(_column(data, "shotsOnTarget"), shots),
        "goals_per90": _per90(goals, minutes),
        "non_penalty_goals_per90": _per90(
            goals - _column(data, "penaltyGoals"), minutes
        ),
        "goal_conversion": _divide(goals, shots),
        "inside_box_shots_per90": _per90(_column(data, "shotsFromInsideTheBox"), minutes),
        "outside_box_shots_per90": _per90(
            _column(data, "shotsFromOutsideTheBox"), minutes
        ),
        "box_shot_share": _divide(_column(data, "shotsFromInsideTheBox"), shots),
        "outside_shot_share": _divide(_column(data, "shotsFromOutsideTheBox"), shots),
        "headed_goals_per90": _per90(_column(data, "headedGoals"), minutes),
        "headed_goal_share": _divide(_column(data, "headedGoals"), goals),
        "left_foot_goal_share": _divide(_column(data, "leftFootGoals"), goals),
        "right_foot_goal_share": _divide(_column(data, "rightFootGoals"), goals),
        "goal_assist_balance": _divide(assists, goals + assists),
        "big_chances_missed_per90": _per90(
            _column(data, "bigChancesMissed"), minutes
        ),
        "set_piece_shots_per90": _per90(_column(data, "shotFromSetPiece"), minutes),
        "set_piece_shot_share": _divide(_column(data, "shotFromSetPiece"), shots),
        "penalties_won_per90": _per90(_column(data, "penaltyWon"), minutes),
        "penalty_goal_share": _divide(_column(data, "penaltyGoals"), goals),
        "attacking_involvement_per90": _per90(shots + creation + contests, minutes),
        "pressing_intensity_per90": _per90(
            _column(data, "possessionWonAttThird") + tackles + interceptions,
            minutes,
        ),
        "attacking_third_recoveries_per90": _per90(
            _column(data, "possessionWonAttThird"), minutes
        ),
        "counterpressing_response": _divide(
            _column(data, "possessionWonAttThird"), losses
        ),
        "high_recovery_share": _divide(
            _column(data, "possessionWonAttThird"),
            _column(data, "possessionWonAttThird") + recoveries,
        ),
        "tackles_per90": _per90(tackles, minutes),
        "interceptions_per90": _per90(interceptions, minutes),
        "ball_recoveries_per90": _per90(recoveries, minutes),
        "defensive_activity_per90": _per90(defensive_actions, minutes),
        "interception_share": _divide(interceptions, tackles + interceptions),
        "clearance_reliance": _divide(clearances, defensive_actions),
        "clearances_per90": _per90(clearances, minutes),
        "blocks_per90": _per90(blocks, minutes),
        "tackle_success": _divide(_column(data, "tacklesWon"), tackles),
        "dribbled_past_per90": _per90(_column(data, "dribbledPast"), minutes),
        "defensive_errors_per90": _per90(
            _column(data, "errorLeadToShot") + _column(data, "errorLeadToGoal"),
            minutes,
        ),
        "duels_per90": _per90(total_duels, minutes),
        "duel_win_rate": _divide(_column(data, "totalDuelsWon"), total_duels),
        "ground_duels_per90": _per90(ground_duels, minutes),
        "ground_duel_reliance": _divide(ground_duels, total_duels),
        "ground_duel_win_rate": _divide(_column(data, "groundDuelsWon"), ground_duels),
        "aerial_duels_per90": _per90(aerial_duels, minutes),
        "aerial_reliance": _divide(aerial_duels, total_duels),
        "aerial_duel_win_rate": _divide(_column(data, "aerialDuelsWon"), aerial_duels),
        "fouls_per90": _per90(_column(data, "fouls"), minutes),
        "cards_per90": _per90(
            _column(data, "yellowCards") + _column(data, "redCards"), minutes
        ),
        "yellow_cards_per90": _per90(_column(data, "yellowCards"), minutes),
        "red_cards_per90": _per90(_column(data, "redCards"), minutes),
        "aggression_index_per90": _per90(
            _column(data, "fouls")
            + 2 * _column(data, "yellowCards")
            + 4 * _column(data, "redCards"),
            minutes,
        ),
        "offsides_per90": _per90(_column(data, "offsides"), minutes),
        "goalkeeper_action_volume_per90": _per90(goalkeeper_actions, minutes),
        "saves_per90": _per90(_column(data, "saves"), minutes),
        "goals_conceded_per90": _per90(_column(data, "goalsConceded"), minutes),
        "goal_kicks_per90": _per90(_column(data, "goalKicks"), minutes),
        "high_claims_per90": _per90(_column(data, "highClaims"), minutes),
        "crosses_not_claimed_per90": _per90(
            _column(data, "crossesNotClaimed"), minutes
        ),
        "claim_control_rate": _divide(
            _column(data, "highClaims"),
            _column(data, "highClaims") + _column(data, "crossesNotClaimed"),
        ),
        "punch_tendency": _divide(
            _column(data, "punches"),
            _column(data, "punches") + _column(data, "highClaims"),
        ),
        "caught_save_share": _divide(
            _column(data, "savesCaught"),
            _column(data, "savesCaught") + _column(data, "savesParried"),
        ),
        "parried_save_share": _divide(
            _column(data, "savesParried"),
            _column(data, "savesCaught") + _column(data, "savesParried"),
        ),
        "inside_box_save_share": _divide(
            _column(data, "savedShotsFromInsideTheBox"), _column(data, "saves")
        ),
        "sweeper_actions_per90": _per90(_column(data, "runsOut"), minutes),
        "sweeper_tendency": _divide(_column(data, "runsOut"), goalkeeper_actions),
        "sweeper_success": _divide(
            _column(data, "successfulRunsOut"), _column(data, "runsOut")
        ),
        "save_percentage": _divide(
            _column(data, "saves"),
            _column(data, "saves") + _column(data, "goalsConceded"),
        ),
        "penalties_faced_per90": _per90(_column(data, "penaltyFaced"), minutes),
        "penalty_save_rate": _divide(
            _column(data, "penaltySave"), _column(data, "penaltyFaced")
        ),
    }
    result = pd.DataFrame(dimensions, index=data.index)
    return result.replace([np.inf, -np.inf], np.nan)


def _add_robust_scores(
    profiles: pd.DataFrame,
    cohort_columns: list[str],
) -> pd.DataFrame:
    """Add robust z-scores and bounded 0-100 scores within comparable cohorts."""
    result = profiles.copy()
    grouped = result.groupby(cohort_columns, sort=False, dropna=False)
    robust_values = pd.DataFrame(
        {
            f"robust_{dimension}": grouped[dimension].transform(_robust_scale)
            for dimension in STYLE_DIMENSION_COLUMNS
        },
        index=result.index,
    )
    score_values = pd.DataFrame(
        {
            f"score_{dimension}": 50
            + 50 * np.tanh(robust_values[f"robust_{dimension}"] / 2)
            for dimension in STYLE_DIMENSION_COLUMNS
        },
        index=result.index,
    )
    return pd.concat([result, robust_values, score_values], axis="columns")


def _add_style_embeddings(profiles: pd.DataFrame) -> pd.DataFrame:
    """Add group-balanced, unit-length embeddings of tactical behaviour.

    Execution dimensions such as pass accuracy and duel success are excluded:
    the embedding represents style rather than quality. Missing robust values
    are treated as the cohort median (zero), while coverage is exposed so a
    caller can reject profiles with insufficient evidence. Feature values are
    divided by the square root of their group size before normalization so a
    large group such as attacking does not dominate a smaller style group.
    """
    robust_columns = [
        f"robust_{dimension}" for dimension in TEAM_STYLE_EMBEDDING_DIMENSIONS
    ]
    vectors = profiles[robust_columns].copy()
    coverage = vectors.notna().mean(axis="columns")
    vectors = vectors.fillna(0.0)

    group_sizes: dict[str, int] = {}
    for dimension in TEAM_STYLE_EMBEDDING_DIMENSIONS:
        group = DIMENSION_METADATA[dimension]["group"]
        group_sizes[group] = group_sizes.get(group, 0) + 1
    for dimension in TEAM_STYLE_EMBEDDING_DIMENSIONS:
        group = DIMENSION_METADATA[dimension]["group"]
        vectors[f"robust_{dimension}"] /= np.sqrt(group_sizes[group])

    row_lengths = np.sqrt((vectors**2).sum(axis="columns"))
    available = profiles["profile_available"].fillna(False) & row_lengths.gt(0)
    normalized = vectors.div(row_lengths.replace(0, 1), axis="index").where(
        available
    )
    normalized.columns = [
        f"embedding_style_{dimension}"
        for dimension in TEAM_STYLE_EMBEDDING_DIMENSIONS
    ]

    result = profiles.copy()
    result["embedding_feature_coverage"] = coverage.where(
        result["profile_available"], 0.0
    )
    return pd.concat([result, normalized], axis="columns")


def _robust_scale(values: pd.Series) -> pd.Series:
    """Scale a cohort by median/IQR, falling back to median absolute deviation."""
    numeric = pd.to_numeric(values, errors="coerce")
    available = numeric.dropna()
    if available.empty:
        return pd.Series(np.nan, index=values.index, dtype=float)

    median = available.median()
    scale = available.quantile(0.75) - available.quantile(0.25)
    if not np.isfinite(scale) or scale == 0:
        scale = 1.4826 * (available - median).abs().median()
    if not np.isfinite(scale) or scale == 0:
        output = pd.Series(np.nan, index=values.index, dtype=float)
        output.loc[numeric.notna()] = 0.0
        return output
    return (numeric - median) / scale


def _profile_metadata_columns() -> list[str]:
    return [
        "season_year",
        "team_id",
        "player_position",
        "team_name",
        "competition",
        "player_count",
        "source_row_count",
        "minutesPlayed",
    ]


def _required_source_columns() -> set[str]:
    """Return source totals used by one or more profile dimensions."""
    return {
        "minutesPlayed", "totalPasses", "touches", "totalOwnHalfPasses",
        "totalOppositionHalfPasses", "accurateFinalThirdPasses",
        "accurateOppositionHalfPasses", "accuratePasses", "totalLongBalls",
        "accurateLongBalls", "totalChippedPasses", "accurateChippedPasses",
        "totalCross", "accurateCrosses", "keyPasses", "totalAttemptAssist",
        "bigChancesCreated", "passToAssist", "assists", "totalContest",
        "successfulDribbles", "wasFouled",
        "possessionLost", "dispossessed", "totalShots", "shotsOnTarget",
        "shotsFromInsideTheBox", "shotsFromOutsideTheBox", "headedGoals", "goals",
        "leftFootGoals", "rightFootGoals", "bigChancesMissed", "penaltyGoals",
        "penaltyWon", "shotFromSetPiece", "possessionWonAttThird", "tackles",
        "tacklesWon", "interceptions",
        "ballRecovery", "clearances", "blockedShots", "outfielderBlocks",
        "errorLeadToShot", "errorLeadToGoal", "dribbledPast", "totalDuelsWon",
        "duelLost", "groundDuelsWon", "aerialDuelsWon", "aerialLost", "fouls",
        "yellowCards", "redCards",
        "offsides", "saves", "goalsConceded", "highClaims", "punches",
        "crossesNotClaimed", "savesCaught", "savesParried",
        "savedShotsFromInsideTheBox", "runsOut", "successfulRunsOut", "goalKicks",
        "penaltyFaced", "penaltySave",
    }


def _column(dataframe: pd.DataFrame, name: str) -> pd.Series:
    if name not in dataframe:
        return pd.Series(np.nan, index=dataframe.index, dtype=float)
    return pd.to_numeric(dataframe[name], errors="coerce")


def _per90(values: pd.Series, minutes: pd.Series) -> pd.Series:
    return 90 * _divide(values, minutes)


def _divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    numerator_values = pd.to_numeric(numerator, errors="coerce").to_numpy(dtype=float)
    denominator_values = pd.to_numeric(denominator, errors="coerce").to_numpy(dtype=float)
    output = np.full(len(numerator_values), np.nan, dtype=float)
    valid = (
        np.isfinite(numerator_values)
        & np.isfinite(denominator_values)
        & (denominator_values != 0)
    )
    np.divide(numerator_values, denominator_values, out=output, where=valid)
    return pd.Series(output, index=numerator.index)


def _join_unique_values(values: pd.Series) -> str:
    unique_values: list[str] = []
    for value in values.dropna().astype(str):
        for item in value.split(","):
            item = item.strip()
            if item and item not in unique_values:
                unique_values.append(item)
    return ",".join(unique_values)


def _validate_player_metadata(player_metadata: pd.DataFrame) -> None:
    required = {"player_id", "player_position"}
    missing = sorted(required - set(player_metadata.columns))
    if missing:
        raise ValueError(f"Player metadata is missing columns: {missing}")
    if player_metadata["player_id"].duplicated().any():
        raise ValueError("Player metadata must contain one row per player_id")
