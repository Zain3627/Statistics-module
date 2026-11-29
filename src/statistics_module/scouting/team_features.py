"""T4 team feature catalogue (123 features), derived solely from additive player counts.

Ported unchanged from archive/src/statistics_module/team_embedding/features.py.

The value of a ratio with a zero or unavailable denominator is missing. Field
names remain separate from the historical provider's percentage columns.
"""

from __future__ import annotations

from collections.abc import Mapping
import math

# (output name, provider count). Every count feature is per club match.
PER_MATCH = dict([
    ("passes_per_match", "totalPasses"), ("completed_passes_per_match", "accuratePasses"),
    ("touches_per_match", "touches"), ("own_half_passes_per_match", "totalOwnHalfPasses"),
    ("opposition_half_passes_per_match", "totalOppositionHalfPasses"),
    ("accurate_final_third_passes_per_match", "accurateFinalThirdPasses"),
    ("long_balls_per_match", "totalLongBalls"),
    ("accurate_long_balls_per_match", "accurateLongBalls"),
    ("chipped_passes_per_match", "totalChippedPasses"),
    ("accurate_chipped_passes_per_match", "accurateChippedPasses"),
    ("crosses_per_match", "totalCross"), ("accurate_crosses_per_match", "accurateCrosses"),
    ("key_passes_per_match", "keyPasses"),
    ("shot_assists_per_match", "totalAttemptAssist"),
    ("big_chances_created_per_match", "bigChancesCreated"),
    ("passes_leading_to_assists_per_match", "passToAssist"),
    ("assists_per_match", "assists"),
    ("expected_assists_per_match", "expectedAssists"),
    ("shots_per_match", "totalShots"), ("on_target_shots_per_match", "shotsOnTarget"),
    ("off_target_shots_per_match", "shotsOffTarget"),
    ("blocked_attacking_shots_per_match", "blockedShots"),
    ("inside_box_shots_per_match", "shotsFromInsideTheBox"),
    ("outside_box_shots_per_match", "shotsFromOutsideTheBox"),
    ("set_piece_shots_per_match", "shotFromSetPiece"),
    ("woodwork_hits_per_match", "hitWoodwork"),
    ("big_chances_missed_per_match", "bigChancesMissed"),
    ("goals_per_match", "goals"), ("expected_goals_per_match", "expectedGoals"),
    ("inside_box_goals_per_match", "goalsFromInsideTheBox"),
    ("outside_box_goals_per_match", "goalsFromOutsideTheBox"),
    ("free_kick_goals_per_match", "freeKickGoal"),
    ("penalties_won_per_match", "penaltyWon"),
    ("penalties_taken_per_match", "penaltiesTaken"),
    ("penalty_goals_per_match", "penaltyGoals"),
    ("dribble_attempts_per_match", "totalContest"),
    ("successful_dribbles_per_match", "successfulDribbles"),
    ("possession_losses_per_match", "possessionLost"),
    ("dispossessions_per_match", "dispossessed"),
    ("fouls_won_per_match", "wasFouled"),
    ("tackles_per_match", "tackles"), ("tackles_won_per_match", "tacklesWon"),
    ("interceptions_per_match", "interceptions"),
    ("ball_recoveries_per_match", "ballRecovery"),
    ("attacking_third_possession_wins_per_match", "possessionWonAttThird"),
    ("clearances_per_match", "clearances"),
    ("defensive_outfielder_blocks_per_match", "outfielderBlocks"),
    ("dribbled_past_per_match", "dribbledPast"),
    ("errors_leading_to_shots_per_match", "errorLeadToShot"),
    ("errors_leading_to_goals_per_match", "errorLeadToGoal"),
    ("duels_won_per_match", "totalDuelsWon"), ("duels_lost_per_match", "duelLost"),
    ("ground_duels_won_per_match", "groundDuelsWon"),
    ("aerial_duels_won_per_match", "aerialDuelsWon"),
    ("aerial_duels_lost_per_match", "aerialLost"),
    ("fouls_committed_per_match", "fouls"),
    ("yellow_cards_per_match", "yellowCards"),
    ("red_cards_per_match", "redCards"), ("offsides_per_match", "offsides"),
    ("saves_per_match", "saves"),
    ("gk_goals_conceded_per_match", "goalsConceded"),
    ("inside_box_goals_conceded_per_match", "goalsConcededInsideTheBox"),
    ("outside_box_goals_conceded_per_match", "goalsConcededOutsideTheBox"),
    ("inside_box_saves_per_match", "savedShotsFromInsideTheBox"),
    ("outside_box_saves_per_match", "savedShotsFromOutsideTheBox"),
    ("goal_kicks_per_match", "goalKicks"),
    ("high_claims_per_match", "highClaims"), ("punches_per_match", "punches"),
    ("crosses_not_claimed_per_match", "crossesNotClaimed"),
    ("caught_saves_per_match", "savesCaught"),
    ("parried_saves_per_match", "savesParried"),
    ("runs_out_per_match", "runsOut"),
    ("successful_runs_out_per_match", "successfulRunsOut"),
    ("penalties_faced_per_match", "penaltyFaced"),
    ("penalties_saved_per_match", "penaltySave"),
])

GK_COUNTS = set(list(PER_MATCH.values())[-16:])
GK_EVIDENCE = GK_COUNTS - {"goalKicks", "goalsConceded", "goalsConcededInsideTheBox", "goalsConcededOutsideTheBox"}
COUNTS = set(PER_MATCH.values()) | {
    "accurateOwnHalfPasses", "accurateOppositionHalfPasses", "goals", "penaltyGoals",
    "aerialDuelsWon", "groundDuelsWon", "duelLost", "aerialLost", "totalDuelsWon",
    "totalShots", "totalPasses", "accuratePasses", "touches", "totalOwnHalfPasses",
    "totalOppositionHalfPasses", "expectedGoals", "expectedAssists", "saves", "goalsConceded",
}

# (output name, numerator, denominator, multiplier)
RATIOS = [
    ("pass_completion_rate", "accuratePasses", "totalPasses", 1),
    ("passes_per_touch", "totalPasses", "touches", 1),
    ("opposition_half_pass_share", "totalOppositionHalfPasses", "totalPasses", 1),
    ("own_half_pass_completion", "accurateOwnHalfPasses", "totalOwnHalfPasses", 1),
    ("opposition_half_pass_completion", "accurateOppositionHalfPasses", "totalOppositionHalfPasses", 1),
    ("accurate_final_third_pass_share", "accurateFinalThirdPasses", "accuratePasses", 1),
    ("long_ball_share_of_passes", "totalLongBalls", "totalPasses", 1),
    ("long_ball_accuracy", "accurateLongBalls", "totalLongBalls", 1),
    ("chipped_pass_share_of_passes", "totalChippedPasses", "totalPasses", 1),
    ("chipped_pass_accuracy", "accurateChippedPasses", "totalChippedPasses", 1),
    ("cross_accuracy", "accurateCrosses", "totalCross", 1),
    ("crosses_per_100_passes", "totalCross", "totalPasses", 100),
    ("crosses_per_shot", "totalCross", "totalShots", 1),
    ("key_passes_per_100_passes", "keyPasses", "totalPasses", 100),
    ("big_chances_per_shot_assist", "bigChancesCreated", "totalAttemptAssist", 1),
    ("assists_per_shot_assist", "assists", "totalAttemptAssist", 1),
    ("inside_box_shot_share", "shotsFromInsideTheBox", "totalShots", 1),
    ("set_piece_shot_share", "shotFromSetPiece", "totalShots", 1),
    ("on_target_shot_rate", "shotsOnTarget", "totalShots", 1),
    ("goals_per_shot", "goals", "totalShots", 1),
    ("non_penalty_goals_per_total_shot", "non_penalty_goals", "totalShots", 1),
    ("goals_relative_to_expected_goals", "goals", "expectedGoals", 1),
    ("outside_box_goal_share", "goalsFromOutsideTheBox", "goals", 1),
    ("dribble_success_rate", "successfulDribbles", "totalContest", 1),
    ("dribble_attempts_per_100_touches", "totalContest", "touches", 100),
    ("successful_dribbles_per_100_touches", "successfulDribbles", "touches", 100),
    ("possession_losses_per_100_touches", "possessionLost", "touches", 100),
    ("fouls_won_per_100_touches", "wasFouled", "touches", 100),
    ("tackle_success_rate", "tacklesWon", "tackles", 1),
    ("interception_share_of_tackles_and_interceptions", "interceptions", "tackles_and_interceptions", 1),
    ("clearance_share_of_defensive_actions", "clearances", "defensive_actions", 1),
    ("overall_duel_win_rate", "totalDuelsWon", "duels_contested", 1),
    ("ground_duel_win_rate", "groundDuelsWon", "ground_duels_contested", 1),
    ("aerial_duel_win_rate", "aerialDuelsWon", "aerial_duels_contested", 1),
    ("aerial_share_of_duels", "aerial_duels_contested", "duels_contested", 1),
    ("yellow_cards_per_100_fouls", "yellowCards", "fouls", 100),
    ("red_cards_per_100_fouls", "redCards", "fouls", 100),
    ("save_rate", "saves", "shots_faced", 1),
    ("inside_box_share_of_saves", "savedShotsFromInsideTheBox", "saves", 1),
    ("caught_save_share", "savesCaught", "caught_and_parried", 1),
    ("punch_share_of_high_ball_actions", "punches", "punches_and_claims", 1),
    ("high_claim_rate", "highClaims", "claims_and_unclaimed", 1),
    ("run_out_success_rate", "successfulRunsOut", "runsOut", 1),
    ("penalty_save_rate", "penaltySave", "penaltyFaced", 1),
]

EXTRA_PER_MATCH = (
    "non_penalty_goals_per_match", "duels_contested_per_match",
    "ground_duels_contested_per_match", "aerial_duels_contested_per_match",
)
FEATURES = list(PER_MATCH) + list(EXTRA_PER_MATCH) + [spec[0] for spec in RATIOS]


def features(counts: Mapping[str, float], matches: float, position: str) -> dict[str, float | None]:
    """Compute all approved features for a club, league or position unit."""
    values = dict(counts)

    def add(name: str, *fields: str) -> None:
        numbers = [values.get(field) for field in fields]
        values[name] = sum(numbers) if all(number is not None and math.isfinite(number) for number in numbers) else None

    ground_valid = all(values.get(field) is not None for field in ("totalDuelsWon", "groundDuelsWon", "aerialDuelsWon")) and abs(values["totalDuelsWon"] - values["groundDuelsWon"] - values["aerialDuelsWon"]) <= 1e-6
    if values.get("duelLost") is not None and values.get("aerialLost") is not None:
        diff = values["duelLost"] - values["aerialLost"]
        values["ground_duels_lost"] = diff if diff >= 0 and ground_valid else None
    else:
        values["ground_duels_lost"] = None
    if values.get("goals") is not None and values.get("penaltyGoals") is not None:
        values["non_penalty_goals"] = values["goals"] - values["penaltyGoals"]
        if values["non_penalty_goals"] < 0:
            values["non_penalty_goals"] = None
    add("duels_contested", "totalDuelsWon", "duelLost")
    add("ground_duels_contested", "groundDuelsWon", "ground_duels_lost")
    add("aerial_duels_contested", "aerialDuelsWon", "aerialLost")
    add("tackles_and_interceptions", "tackles", "interceptions")
    add("defensive_actions", "tackles", "interceptions", "clearances")
    add("shots_faced", "saves", "goalsConceded")
    add("caught_and_parried", "savesCaught", "savesParried")
    add("punches_and_claims", "punches", "highClaims")
    add("claims_and_unclaimed", "highClaims", "crossesNotClaimed")
    result = {
        name: (values.get(field) / matches if values.get(field) is not None and matches > 0 else None)
        for name, field in PER_MATCH.items()
    }
    result.update({name: (values.get(field) / matches if values.get(field) is not None and matches > 0 else None)
                   for name, field in zip(EXTRA_PER_MATCH, ("non_penalty_goals", "duels_contested", "ground_duels_contested", "aerial_duels_contested"))})
    for name, numerator, denominator, factor in RATIOS:
        top, bottom = values.get(numerator), values.get(denominator)
        result[name] = factor * top / bottom if top is not None and bottom is not None and bottom > 0 else None
    if position not in ("ALL", "G"):
        for name, field in PER_MATCH.items():
            if field in GK_COUNTS:
                result[name] = None
        for name, _, denominator, _ in RATIOS:
            if denominator in {"shots_faced", "saves", "caught_and_parried", "punches_and_claims", "claims_and_unclaimed", "runsOut", "penaltyFaced"}:
                result[name] = None
    return result


# AE v3: team feature groups for group-balanced reconstruction (each group
# counts equally; every feature belongs to exactly one group).
TEAM_FEATURE_GROUPS = {
    "passing": ("passes_per_match", "completed_passes_per_match", "touches_per_match", "own_half_passes_per_match",
                "opposition_half_passes_per_match", "accurate_final_third_passes_per_match", "pass_completion_rate",
                "passes_per_touch", "opposition_half_pass_share", "own_half_pass_completion",
                "opposition_half_pass_completion", "accurate_final_third_pass_share"),
    "long_passing": ("long_balls_per_match", "accurate_long_balls_per_match", "chipped_passes_per_match",
                     "accurate_chipped_passes_per_match", "long_ball_share_of_passes", "long_ball_accuracy",
                     "chipped_pass_share_of_passes", "chipped_pass_accuracy"),
    "crossing": ("crosses_per_match", "accurate_crosses_per_match", "cross_accuracy", "crosses_per_100_passes",
                 "crosses_per_shot"),
    "creating": ("key_passes_per_match", "shot_assists_per_match", "big_chances_created_per_match",
                 "passes_leading_to_assists_per_match", "assists_per_match", "expected_assists_per_match",
                 "key_passes_per_100_passes", "big_chances_per_shot_assist", "assists_per_shot_assist"),
    "shooting": ("shots_per_match", "on_target_shots_per_match", "off_target_shots_per_match",
                 "blocked_attacking_shots_per_match", "inside_box_shots_per_match", "outside_box_shots_per_match",
                 "woodwork_hits_per_match", "big_chances_missed_per_match", "inside_box_shot_share",
                 "on_target_shot_rate", "offsides_per_match"),
    "goals": ("goals_per_match", "expected_goals_per_match", "inside_box_goals_per_match",
              "outside_box_goals_per_match", "non_penalty_goals_per_match", "goals_per_shot",
              "non_penalty_goals_per_total_shot", "goals_relative_to_expected_goals", "outside_box_goal_share"),
    "set_pieces": ("set_piece_shots_per_match", "free_kick_goals_per_match", "penalties_won_per_match",
                   "penalties_taken_per_match", "penalty_goals_per_match", "set_piece_shot_share"),
    "carrying": ("dribble_attempts_per_match", "successful_dribbles_per_match", "possession_losses_per_match",
                 "dispossessions_per_match", "fouls_won_per_match", "dribble_success_rate",
                 "dribble_attempts_per_100_touches", "successful_dribbles_per_100_touches",
                 "possession_losses_per_100_touches", "fouls_won_per_100_touches"),
    "defending": ("tackles_per_match", "tackles_won_per_match", "interceptions_per_match", "ball_recoveries_per_match",
                  "attacking_third_possession_wins_per_match", "clearances_per_match",
                  "defensive_outfielder_blocks_per_match", "dribbled_past_per_match",
                  "errors_leading_to_shots_per_match", "errors_leading_to_goals_per_match", "tackle_success_rate",
                  "interception_share_of_tackles_and_interceptions", "clearance_share_of_defensive_actions"),
    "duels": ("duels_won_per_match", "duels_lost_per_match", "ground_duels_won_per_match", "aerial_duels_won_per_match",
              "aerial_duels_lost_per_match", "duels_contested_per_match", "ground_duels_contested_per_match",
              "aerial_duels_contested_per_match", "overall_duel_win_rate", "ground_duel_win_rate",
              "aerial_duel_win_rate", "aerial_share_of_duels"),
    "discipline": ("fouls_committed_per_match", "yellow_cards_per_match", "red_cards_per_match",
                   "yellow_cards_per_100_fouls", "red_cards_per_100_fouls"),
    "goalkeeping": ("saves_per_match", "gk_goals_conceded_per_match", "inside_box_goals_conceded_per_match",
                    "outside_box_goals_conceded_per_match", "inside_box_saves_per_match", "outside_box_saves_per_match",
                    "goal_kicks_per_match", "high_claims_per_match", "punches_per_match",
                    "crosses_not_claimed_per_match", "caught_saves_per_match", "parried_saves_per_match",
                    "runs_out_per_match", "successful_runs_out_per_match", "penalties_faced_per_match",
                    "penalties_saved_per_match", "save_rate", "inside_box_share_of_saves", "caught_save_share",
                    "punch_share_of_high_ball_actions", "high_claim_rate", "run_out_success_rate", "penalty_save_rate"),
}


def team_group_indices() -> list[list[int]]:
    """Group membership as positions in FEATURES (one block)."""
    order = {name: index for index, name in enumerate(FEATURES)}
    members = [name for group in TEAM_FEATURE_GROUPS.values() for name in group]
    if sorted(members) != sorted(FEATURES) or len(members) != len(set(members)):
        missing = set(FEATURES) - set(members)
        raise ValueError(f"Team feature groups must cover every feature exactly once (missing {sorted(missing)})")
    return [[order[name] for name in group] for group in TEAM_FEATURE_GROUPS.values()]
