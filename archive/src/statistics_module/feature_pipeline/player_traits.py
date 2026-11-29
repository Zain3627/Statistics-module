"""Engineer audited player traits and position-specific style embeddings."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .trait_catalogue import TRAIT_DEFINITIONS, validate_catalogue


IDENTITY_COLUMNS = [
    "player_id", "player_name", "team_id", "team_name", "season_year",
    "competition", "seasons_aggregated", "teams_represented",
    "player_position", "player_date_of_birth", "player_height_cm",
    "player_preferred_foot", "player_country_name", "player_market_value",
    "player_contract_until_timestamp", "minutesPlayed", "appearances",
    "matchesStarted",
]

HEATMAP_COLUMNS = [
    "heatmap_matches", "heatmap_points", "heatmap_mean_x", "heatmap_mean_y",
    "heatmap_std_x", "heatmap_std_y", "heatmap_defensive_third_share",
    "heatmap_middle_third_share", "heatmap_attacking_third_share",
    "heatmap_left_share", "heatmap_center_share", "heatmap_right_share",
    "heatmap_grid_entropy",
]

PRIOR_QUANTILE = 0.25


def prepare_player_trait_profiles(
    dataframe: pd.DataFrame,
    *,
    cohort_columns: list[str],
    minimum_minutes: float = 450,
) -> pd.DataFrame:
    """Return compact raw traits, position-relative levels, and style vectors.

    Scaling and small-sample adjustment happen internally. Intermediate robust
    and adjusted columns are deliberately not exported.
    """
    validate_catalogue()
    _validate_source_semantics(dataframe)

    working = dataframe.copy()
    working = _add_evidence_columns(working)
    raw = _calculate_raw_traits(working)

    valid_positions = working["player_position"].isin(["G", "D", "M", "F"])
    eligible = valid_positions & working["minutesPlayed"].ge(minimum_minutes)
    working = working.loc[eligible].copy()
    raw = raw.loc[eligible].copy()
    adjusted = pd.DataFrame(index=working.index)

    for trait in TRAIT_DEFINITIONS:
        applicable = working["player_position"].isin(trait.positions)
        raw.loc[~applicable, trait.key] = np.nan
        adjusted[trait.key] = _shrink_to_cohort(
            raw[trait.key],
            _column(working, trait.sample_column),
            working,
            cohort_columns,
        ).where(applicable)

    levels = pd.DataFrame(index=working.index)
    for trait in TRAIT_DEFINITIONS:
        robust = adjusted.groupby(
            [working[column] for column in cohort_columns],
            dropna=False,
        )[trait.key].transform(_robust_scale)
        levels[f"trait_level_{trait.key}"] = 50 + 50 * np.tanh(robust)

    embeddings = _style_embeddings(adjusted, working, cohort_columns)
    raw.columns = [f"raw_{column}" for column in raw.columns]

    heatmap_levels = pd.DataFrame(index=working.index)
    for column in HEATMAP_COLUMNS:
        if column in {"heatmap_matches", "heatmap_points"} or column not in working:
            continue
        values = pd.to_numeric(working[column], errors="coerce").where(
            pd.to_numeric(working["heatmap_matches"], errors="coerce").ge(3)
        )
        scaled = values.groupby(working["player_position"]).transform(_robust_scale)
        heatmap_levels[f"trait_level_{column}"] = 50 + 50 * np.tanh(scaled)

    evidence_columns = sorted(
        {
            trait.sample_column
            for trait in TRAIT_DEFINITIONS
            if trait.sample_column != "minutesPlayed"
        }
    )
    output_columns = [
        column for column in IDENTITY_COLUMNS if column in working.columns
    ]
    output_columns.extend(column for column in HEATMAP_COLUMNS if column in working.columns)
    output_columns.extend(
        column for column in evidence_columns if column in working.columns
    )
    output = pd.concat(
        [working[output_columns], raw, levels, heatmap_levels, embeddings],
        axis="columns",
    ).copy()
    output["profile_available"] = True
    return output.reset_index(drop=True)


def _calculate_raw_traits(data: pd.DataFrame) -> pd.DataFrame:
    minutes = _column(data, "minutesPlayed")
    passes = _column(data, "totalPasses")
    touches = _column(data, "touches")
    shots = _column(data, "totalShots")
    contests = _column(data, "totalContest")
    long_balls = _column(data, "totalLongBalls")
    crosses = _column(data, "totalCross")
    tackles = _column(data, "tackles")
    recoveries = _column(data, "ballRecovery")
    clearances = _column(data, "clearances")
    interceptions = _column(data, "interceptions")
    total_duels = _column(data, "_total_duels")
    ground_duels = _column(data, "_ground_duels")
    aerial_duels = _column(data, "_aerial_duels")

    values: dict[str, pd.Series] = {
        "passes_per90": _per90(passes, minutes),
        "touches_per90": _per90(touches, minutes),
        "passes_per_touch": _divide(passes, touches),
        "own_half_pass_share": _divide(_column(data, "totalOwnHalfPasses"), passes),
        "opposition_half_pass_share": _divide(_column(data, "totalOppositionHalfPasses"), passes),
        "opposition_half_passes_per90": _per90(_column(data, "totalOppositionHalfPasses"), minutes),
        "final_third_passes_per90": _per90(_column(data, "accurateFinalThirdPasses"), minutes),
        "final_third_pass_share": _divide(_column(data, "accurateFinalThirdPasses"), passes),
        "pass_accuracy": _divide(_column(data, "accuratePasses"), passes),
        "possession_losses_per90": _per90(_column(data, "possessionLost"), minutes),
        "possession_losses_per100_touches": 100 * _divide(_column(data, "possessionLost"), touches),
        "dispossessed_per90": _per90(_column(data, "dispossessed"), minutes),
        "long_balls_per90": _per90(long_balls, minutes),
        "long_ball_share": _divide(long_balls, passes),
        "long_ball_accuracy": _divide(_column(data, "accurateLongBalls"), long_balls),
        "chipped_passes_per90": _per90(_column(data, "totalChippedPasses"), minutes),
        "chipped_pass_share": _divide(_column(data, "totalChippedPasses"), passes),
        "chipped_pass_accuracy": _divide(_column(data, "accurateChippedPasses"), _column(data, "totalChippedPasses")),
        "crosses_per90": _per90(crosses, minutes),
        "crossing_share": _divide(crosses, passes),
        "cross_accuracy": _divide(_column(data, "accurateCrosses"), crosses),
        "key_passes_per90": _per90(_column(data, "keyPasses"), minutes),
        "big_chances_created_per90": _per90(_column(data, "bigChancesCreated"), minutes),
        "expected_assists_per90": _per90(_column(data, "expectedAssists"), minutes),
        "assists_per90": _per90(_column(data, "assists"), minutes),
        "dribble_attempts_per90": _per90(contests, minutes),
        "successful_dribbles_per90": _per90(_column(data, "successfulDribbles"), minutes),
        "dribble_success": _divide(_column(data, "successfulDribbles"), contests),
        "dribble_reliance": _divide(contests, touches),
        "fouls_won_per90": _per90(_column(data, "wasFouled"), minutes),
        "shots_per90": _per90(shots, minutes),
        "shots_on_target_per90": _per90(_column(data, "shotsOnTarget"), minutes),
        "shot_accuracy": _divide(_column(data, "shotsOnTarget"), shots),
        "expected_goals_per90": _per90(_column(data, "expectedGoals"), minutes),
        "expected_goals_per_shot": _divide(_column(data, "expectedGoals"), shots),
        "goals_per90": _per90(_column(data, "goals"), minutes),
        "non_penalty_goals_per90": _per90(_column(data, "goals") - _column(data, "penaltyGoals"), minutes),
        "goals_minus_xg_per90": _per90(_column(data, "goals") - _column(data, "expectedGoals"), minutes),
        "goal_conversion": _divide(_column(data, "goals"), shots),
        "inside_box_shots_per90": _per90(_column(data, "shotsFromInsideTheBox"), minutes),
        "outside_box_shots_per90": _per90(_column(data, "shotsFromOutsideTheBox"), minutes),
        "box_shot_share": _divide(_column(data, "shotsFromInsideTheBox"), shots),
        "big_chances_missed_per90": _per90(_column(data, "bigChancesMissed"), minutes),
        "headed_goals_per90": _per90(_column(data, "headedGoals"), minutes),
        "penalties_won_per90": _per90(_column(data, "penaltyWon"), minutes),
        "offsides_per90": _per90(_column(data, "offsides"), minutes),
        "attacking_third_recoveries_per90": _per90(_column(data, "possessionWonAttThird"), minutes),
        "tackles_per90": _per90(tackles, minutes),
        "tackle_success": _divide(_column(data, "tacklesWon"), tackles),
        "interceptions_per90": _per90(interceptions, minutes),
        "ball_recoveries_per90": _per90(recoveries, minutes),
        "clearances_per90": _per90(clearances, minutes),
        "clearance_reliance": _divide(clearances, tackles + interceptions + clearances + recoveries),
        "defensive_blocks_per90": _per90(_column(data, "outfielderBlocks"), minutes),
        "defensive_activity_per90": _per90(tackles + interceptions + clearances + recoveries, minutes),
        "dribbled_past_per90": _per90(_column(data, "dribbledPast"), minutes),
        "defensive_errors_per90": _per90(_column(data, "errorLeadToShot") + _column(data, "errorLeadToGoal"), minutes),
        "duels_per90": _per90(total_duels, minutes),
        "duel_win_rate": _divide(_column(data, "totalDuelsWon"), total_duels),
        "ground_duels_per90": _per90(ground_duels, minutes),
        "ground_duel_win_rate": _divide(_column(data, "groundDuelsWon"), ground_duels),
        "aerial_duels_per90": _per90(aerial_duels, minutes),
        "aerial_duel_win_rate": _divide(_column(data, "aerialDuelsWon"), aerial_duels),
        "aerial_reliance": _divide(aerial_duels, total_duels),
        "fouls_per90": _per90(_column(data, "fouls"), minutes),
        "yellow_cards_per90": _per90(_column(data, "yellowCards"), minutes),
        "dismissals_per90": _per90(_column(data, "directRedCards") + _column(data, "yellowRedCards"), minutes),
        "distance_covered_per90": _per90(_column(data, "kilometersCovered"), minutes),
        "sprints_per90": _per90(_column(data, "numberOfSprints"), minutes),
        "top_speed": _column(data, "topSpeed"),
        "saves_per90": _per90(_column(data, "saves"), minutes),
        "save_percentage": _divide(_column(data, "saves"), _column(data, "_shots_faced")),
        "inside_box_save_rate": _divide(_column(data, "savedShotsFromInsideTheBox"), _column(data, "_inside_box_shots_faced")),
        "outside_box_save_rate": _divide(_column(data, "savedShotsFromOutsideTheBox"), _column(data, "_outside_box_shots_faced")),
        "goals_conceded_per90": _per90(_column(data, "goalsConceded"), minutes),
        "high_claims_per90": _per90(_column(data, "highClaims"), minutes),
        "crosses_not_claimed_per90": _per90(_column(data, "crossesNotClaimed"), minutes),
        "claim_success_proxy": _divide(_column(data, "highClaims"), _column(data, "_claim_events")),
        "punch_share": _divide(_column(data, "punches"), _column(data, "_claim_or_punch")),
        "caught_save_share": _divide(_column(data, "savesCaught"), _column(data, "_caught_or_parried")),
        "sweeper_actions_per90": _per90(_column(data, "runsOut"), minutes),
        "sweeper_success": _divide(_column(data, "successfulRunsOut"), _column(data, "runsOut")),
        "penalty_save_rate": _divide(_column(data, "penaltySave"), _column(data, "penaltyFaced")),
    }
    missing = sorted({trait.key for trait in TRAIT_DEFINITIONS} - set(values))
    if missing:
        raise ValueError(f"No calculation exists for catalogue traits: {missing}")
    return pd.DataFrame(values, index=data.index).replace([np.inf, -np.inf], np.nan)


def _add_evidence_columns(data: pd.DataFrame) -> pd.DataFrame:
    result = data.copy()
    result["_total_duels"] = _column(result, "totalDuelsWon") + _column(result, "duelLost")
    result["_aerial_duels"] = _column(result, "aerialDuelsWon") + _column(result, "aerialLost")
    ground_lost = (_column(result, "duelLost") - _column(result, "aerialLost")).clip(lower=0)
    result["_ground_duels"] = _column(result, "groundDuelsWon") + ground_lost
    result["_shots_faced"] = _column(result, "saves") + _column(result, "goalsConceded")
    result["_inside_box_shots_faced"] = _column(result, "savedShotsFromInsideTheBox") + _column(result, "goalsConcededInsideTheBox")
    result["_outside_box_shots_faced"] = _column(result, "savedShotsFromOutsideTheBox") + _column(result, "goalsConcededOutsideTheBox")
    result["_claim_events"] = _column(result, "highClaims") + _column(result, "crossesNotClaimed")
    result["_claim_or_punch"] = _column(result, "highClaims") + _column(result, "punches")
    result["_caught_or_parried"] = _column(result, "savesCaught") + _column(result, "savesParried")
    return result


def _shrink_to_cohort(
    values: pd.Series,
    opportunities: pd.Series,
    data: pd.DataFrame,
    cohort_columns: list[str],
) -> pd.Series:
    """Shrink values using a position-specific Q25 opportunity prior."""
    grouped_values = values.groupby(
        [data[column] for column in cohort_columns], dropna=False
    )
    medians = grouped_values.transform("median")
    sample = pd.to_numeric(opportunities, errors="coerce").clip(lower=0)
    usable_sample = sample.where(values.notna() & sample.gt(0))
    priors = usable_sample.groupby(data["player_position"], dropna=False).transform(
        lambda position_sample: position_sample.quantile(PRIOR_QUANTILE)
    )
    weight = sample / (sample + priors)
    return (weight * values + (1 - weight) * medians).where(values.notna())


def _style_embeddings(
    adjusted: pd.DataFrame,
    data: pd.DataFrame,
    cohort_columns: list[str],
) -> pd.DataFrame:
    embedding_traits = [trait for trait in TRAIT_DEFINITIONS if trait.embedding]
    robust = pd.DataFrame(index=data.index)
    for trait in embedding_traits:
        robust[trait.key] = adjusted.groupby(
            [data[column] for column in cohort_columns], dropna=False
        )[trait.key].transform(_robust_scale)
        robust.loc[~data["player_position"].isin(trait.positions), trait.key] = 0.0
    robust = robust.fillna(0.0)

    group_sizes: dict[str, int] = {}
    for trait in embedding_traits:
        group_sizes[trait.category] = group_sizes.get(trait.category, 0) + 1
    for trait in embedding_traits:
        robust[trait.key] /= np.sqrt(group_sizes[trait.category])

    lengths = np.sqrt((robust**2).sum(axis="columns")).replace(0, 1)
    normalized = robust.div(lengths, axis="index")
    normalized.columns = [f"embedding_style_{column}" for column in normalized]
    return normalized


def _robust_scale(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    available = numeric.dropna()
    if available.empty:
        return pd.Series(np.nan, index=values.index, dtype=float)
    median = available.median()
    scale = available.quantile(0.75) - available.quantile(0.25)
    if not np.isfinite(scale) or scale == 0:
        scale = 1.4826 * (available - median).abs().median()
    if not np.isfinite(scale) or scale == 0:
        return pd.Series(0.0, index=values.index).where(numeric.notna())
    return ((numeric - median) / scale).clip(-3, 3)


def _validate_source_semantics(data: pd.DataFrame) -> None:
    """Check identities that protect against known semantic mistakes."""
    required = {source for trait in TRAIT_DEFINITIONS for source in trait.raw_sources}
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"Player trait source is missing columns: {missing}")

    shot_parts = (
        _column(data, "shotsOnTarget")
        + _column(data, "shotsOffTarget")
        + _column(data, "blockedShots")
    )
    total_shots = _column(data, "totalShots")
    comparable = shot_parts.notna() & total_shots.notna()
    if comparable.any() and not np.allclose(
        shot_parts[comparable], total_shots[comparable]
    ):
        raise ValueError("Shot outcome fields no longer reconcile with totalShots")

    red_parts = _column(data, "directRedCards") + _column(data, "yellowRedCards")
    red_cards = _column(data, "redCards")
    comparable = red_parts.notna() & red_cards.notna()
    if comparable.any() and not np.allclose(red_parts[comparable], red_cards[comparable]):
        raise ValueError("Red-card component fields no longer reconcile with redCards")


def _column(dataframe: pd.DataFrame, name: str) -> pd.Series:
    if name not in dataframe:
        return pd.Series(np.nan, index=dataframe.index, dtype=float)
    return pd.to_numeric(dataframe[name], errors="coerce")


def _per90(values: pd.Series, minutes: pd.Series) -> pd.Series:
    return 90 * _divide(values, minutes)


def _divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    numerator_values = pd.to_numeric(numerator, errors="coerce").to_numpy(float)
    denominator_values = pd.to_numeric(denominator, errors="coerce").to_numpy(float)
    output = np.full(len(numerator_values), np.nan, dtype=float)
    valid = (
        np.isfinite(numerator_values)
        & np.isfinite(denominator_values)
        & (denominator_values != 0)
    )
    np.divide(numerator_values, denominator_values, out=output, where=valid)
    return pd.Series(output, index=numerator.index)


# Public names for reuse by the v2 trait search (the private names stay for v1 callers).
shrink_to_cohort = _shrink_to_cohort
robust_scale = _robust_scale
