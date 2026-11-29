"""Audited definitions for coach-facing scouting traits.

The catalogue is deliberately conservative.  A trait is admitted only when the
available SofaScore totals support its name and formula.  In particular, the
catalogue does not claim to measure progressive carries, line-breaking passes,
counterpressing sequences, or pressure events because the source contains no
event locations or event sequence.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd


POSITIONS = ("G", "D", "M", "F")
OUTFIELD_POSITIONS = ("D", "M", "F")


@dataclass(frozen=True)
class TraitDefinition:
    """Metadata controlling calculation, search, and interpretation of a trait."""

    key: str
    label: str
    category: str
    kind: str
    positions: tuple[str, ...]
    unit: str
    default_direction: str
    raw_sources: tuple[str, ...]
    sample_column: str
    minimum_opportunities: float
    redundancy_group: str
    prior_method: str = "position_sample_quantile"
    prior_quantile: float = 0.25
    searchable: bool = True
    embedding: bool = False
    team_dimension: str = ""
    coverage_tier: str = "core"
    warning: str = ""


def _trait(
    key: str,
    label: str,
    category: str,
    kind: str,
    positions: tuple[str, ...],
    unit: str,
    direction: str,
    sources: tuple[str, ...],
    sample: str = "minutesPlayed",
    minimum: float = 450,
    redundancy: str = "",
    *,
    embedding: bool = False,
    team_dimension: str = "",
    coverage: str = "core",
    warning: str = "",
    searchable: bool = True,
) -> TraitDefinition:
    return TraitDefinition(
        key=key,
        label=label,
        category=category,
        kind=kind,
        positions=positions,
        unit=unit,
        default_direction=direction,
        raw_sources=sources,
        sample_column=sample,
        minimum_opportunities=minimum,
        redundancy_group=redundancy or key,
        searchable=searchable,
        embedding=embedding,
        team_dimension=team_dimension,
        coverage_tier=coverage,
        warning=warning,
    )


TRAIT_DEFINITIONS: tuple[TraitDefinition, ...] = (
    # Possession and territorial involvement. These are usage measures, not
    # claims about the direction or difficulty of individual passes.
    _trait("passes_per90", "Passes per 90", "possession", "style", POSITIONS, "per90", "neutral", ("totalPasses",), embedding=True, team_dimension="passes_per90"),
    _trait("touches_per90", "Touches per 90", "possession", "style", POSITIONS, "per90", "neutral", ("touches",), embedding=True, team_dimension="touches_per90"),
    _trait("passes_per_touch", "Passes per touch", "possession", "style", POSITIONS, "ratio", "neutral", ("totalPasses", "touches"), "touches", 20, embedding=True, team_dimension="passes_per_touch"),
    _trait("own_half_pass_share", "Own-half pass share", "possession", "style", POSITIONS, "share", "neutral", ("totalOwnHalfPasses", "totalPasses"), "totalPasses", 20, embedding=True, team_dimension="own_half_pass_share"),
    _trait("opposition_half_pass_share", "Opposition-half pass share", "territory", "style", POSITIONS, "share", "neutral", ("totalOppositionHalfPasses", "totalPasses"), "totalPasses", 20, embedding=True, team_dimension="opposition_half_pass_share", warning="A territorial involvement proxy, not a progressive-pass count."),
    _trait("opposition_half_passes_per90", "Opposition-half passes per 90", "territory", "style", POSITIONS, "per90", "neutral", ("totalOppositionHalfPasses",), embedding=True, team_dimension="opposition_half_passes_per90", warning="Does not identify pass direction."),
    _trait("final_third_passes_per90", "Accurate final-third passes per 90", "territory", "style", POSITIONS, "per90", "higher", ("accurateFinalThirdPasses",), embedding=True, team_dimension="final_third_passes_per90"),
    _trait("final_third_pass_share", "Final-third pass share", "territory", "style", POSITIONS, "share", "neutral", ("accurateFinalThirdPasses", "totalPasses"), "totalPasses", 20, embedding=True, team_dimension="final_third_pass_share"),
    _trait("pass_accuracy", "Pass accuracy", "possession", "execution", POSITIONS, "fraction", "higher", ("accuratePasses", "totalPasses"), "totalPasses", 20, "passing_execution", team_dimension="pass_accuracy"),
    _trait("possession_losses_per90", "Possession losses per 90", "security", "risk", POSITIONS, "per90", "lower", ("possessionLost",), redundancy="possession_loss"),
    _trait("possession_losses_per100_touches", "Possession losses per 100 touches", "security", "risk", POSITIONS, "per100", "lower", ("possessionLost", "touches"), "touches", 20, "possession_loss", warning="A touch-retention proxy; loss difficulty and location are unavailable."),
    _trait("dispossessed_per90", "Dispossessed per 90", "security", "risk", OUTFIELD_POSITIONS, "per90", "lower", ("dispossessed",), redundancy="dispossessed"),

    # Distribution and width.
    _trait("long_balls_per90", "Long balls per 90", "directness", "style", POSITIONS, "per90", "neutral", ("totalLongBalls",), embedding=True, team_dimension="long_balls_per90"),
    _trait("long_ball_share", "Long-ball share", "directness", "style", POSITIONS, "share", "neutral", ("totalLongBalls", "totalPasses"), "totalPasses", 20, embedding=True, team_dimension="long_ball_share"),
    _trait("long_ball_accuracy", "Long-ball accuracy", "directness", "execution", POSITIONS, "fraction", "higher", ("accurateLongBalls", "totalLongBalls"), "totalLongBalls", 5, "long_ball_execution", team_dimension="long_ball_accuracy"),
    _trait("chipped_passes_per90", "Chipped passes per 90", "distribution", "style", POSITIONS, "per90", "neutral", ("totalChippedPasses",), embedding=True, team_dimension="chipped_passes_per90"),
    _trait("chipped_pass_share", "Chipped-pass share", "distribution", "style", POSITIONS, "share", "neutral", ("totalChippedPasses", "totalPasses"), "totalPasses", 20, embedding=True, team_dimension="chipped_pass_share"),
    _trait("chipped_pass_accuracy", "Chipped-pass accuracy", "distribution", "execution", POSITIONS, "fraction", "higher", ("accurateChippedPasses", "totalChippedPasses"), "totalChippedPasses", 5, "chipped_execution", team_dimension="chipped_pass_accuracy"),
    _trait("crosses_per90", "Crosses per 90", "width", "style", OUTFIELD_POSITIONS, "per90", "neutral", ("totalCross",), embedding=True, team_dimension="crosses_per90"),
    _trait("crossing_share", "Crossing share", "width", "style", OUTFIELD_POSITIONS, "share", "neutral", ("totalCross", "totalPasses"), "totalPasses", 20, embedding=True, team_dimension="crossing_share"),
    _trait("cross_accuracy", "Cross accuracy", "width", "execution", OUTFIELD_POSITIONS, "fraction", "higher", ("accurateCrosses", "totalCross"), "totalCross", 5, "crossing_execution", team_dimension="cross_accuracy"),

    # Creation. totalAttemptAssist is intentionally excluded because it is an
    # almost exact duplicate of keyPasses in the imported data.
    _trait("key_passes_per90", "Key passes per 90", "creation", "output", OUTFIELD_POSITIONS, "per90", "higher", ("keyPasses",), redundancy="chance_creation", embedding=True, team_dimension="key_passes_per90"),
    _trait("big_chances_created_per90", "Big chances created per 90", "creation", "output", OUTFIELD_POSITIONS, "per90", "higher", ("bigChancesCreated",), redundancy="high_value_creation", embedding=True, team_dimension="big_chances_created_per90"),
    _trait("expected_assists_per90", "Expected assists per 90", "creation", "output", OUTFIELD_POSITIONS, "per90", "higher", ("expectedAssists",), redundancy="chance_value", coverage="conditional"),
    _trait("assists_per90", "Assists per 90", "creation", "output", OUTFIELD_POSITIONS, "per90", "higher", ("assists",), redundancy="assists", team_dimension="assists_per90"),

    # Carrying. No progressive-carry claim is made without event locations.
    _trait("dribble_attempts_per90", "Dribble attempts per 90", "carrying", "style", OUTFIELD_POSITIONS, "per90", "neutral", ("totalContest",), embedding=True, team_dimension="dribble_attempts_per90"),
    _trait("successful_dribbles_per90", "Successful dribbles per 90", "carrying", "output", OUTFIELD_POSITIONS, "per90", "higher", ("successfulDribbles",), redundancy="dribbling_output", team_dimension="successful_dribbles_per90"),
    _trait("dribble_success", "Dribble success", "carrying", "execution", OUTFIELD_POSITIONS, "fraction", "higher", ("successfulDribbles", "totalContest"), "totalContest", 5, "dribbling_output", team_dimension="dribble_success"),
    _trait("dribble_reliance", "Dribble reliance", "carrying", "style", OUTFIELD_POSITIONS, "share", "neutral", ("totalContest", "touches"), "touches", 20, embedding=True, team_dimension="dribble_reliance"),
    _trait("fouls_won_per90", "Fouls won per 90", "carrying", "output", OUTFIELD_POSITIONS, "per90", "higher", ("wasFouled",), team_dimension="fouls_won_per90"),

    # Shooting and scoring.
    _trait("shots_per90", "Shots per 90", "shooting", "style", OUTFIELD_POSITIONS, "per90", "neutral", ("totalShots",), embedding=True, team_dimension="shots_per90"),
    _trait("shots_on_target_per90", "Shots on target per 90", "shooting", "output", OUTFIELD_POSITIONS, "per90", "higher", ("shotsOnTarget",), redundancy="shooting_output", team_dimension="shots_on_target_per90"),
    _trait("shot_accuracy", "Shot accuracy", "shooting", "execution", OUTFIELD_POSITIONS, "fraction", "higher", ("shotsOnTarget", "totalShots"), "totalShots", 5, "shooting_execution", team_dimension="shot_accuracy"),
    _trait("expected_goals_per90", "Expected goals per 90", "shooting", "output", OUTFIELD_POSITIONS, "per90", "higher", ("expectedGoals",), redundancy="goal_threat", coverage="conditional"),
    _trait("expected_goals_per_shot", "Expected goals per shot", "shooting", "execution", OUTFIELD_POSITIONS, "ratio", "higher", ("expectedGoals", "totalShots"), "totalShots", 5, "shot_quality", coverage="conditional", warning="Includes the source provider's expected-goal model and may include penalties."),
    _trait("goals_per90", "Goals per 90", "scoring", "output", OUTFIELD_POSITIONS, "per90", "higher", ("goals",), redundancy="goals", team_dimension="goals_per90"),
    _trait("non_penalty_goals_per90", "Non-penalty goals per 90", "scoring", "output", OUTFIELD_POSITIONS, "per90", "higher", ("goals", "penaltyGoals"), redundancy="goals", team_dimension="non_penalty_goals_per90"),
    _trait("goals_minus_xg_per90", "Goals minus expected goals per 90", "scoring", "execution", OUTFIELD_POSITIONS, "per90", "higher", ("goals", "expectedGoals"), redundancy="finishing", coverage="conditional", warning="Finishing overperformance is volatile and should be interpreted over large samples."),
    _trait("goal_conversion", "Goal conversion", "scoring", "execution", OUTFIELD_POSITIONS, "fraction", "higher", ("goals", "totalShots"), "totalShots", 5, "finishing", team_dimension="goal_conversion"),
    _trait("inside_box_shots_per90", "Inside-box shots per 90", "shooting", "style", OUTFIELD_POSITIONS, "per90", "higher", ("shotsFromInsideTheBox",), embedding=True, team_dimension="inside_box_shots_per90"),
    _trait("outside_box_shots_per90", "Outside-box shots per 90", "shooting", "style", OUTFIELD_POSITIONS, "per90", "neutral", ("shotsFromOutsideTheBox",), embedding=True, team_dimension="outside_box_shots_per90"),
    _trait("box_shot_share", "Box-shot share", "shooting", "style", OUTFIELD_POSITIONS, "share", "neutral", ("shotsFromInsideTheBox", "totalShots"), "totalShots", 5, embedding=True, team_dimension="box_shot_share"),
    _trait("big_chances_missed_per90", "Big chances missed per 90", "scoring", "risk", OUTFIELD_POSITIONS, "per90", "lower", ("bigChancesMissed",), team_dimension="big_chances_missed_per90"),
    _trait("headed_goals_per90", "Headed goals per 90", "scoring", "output", OUTFIELD_POSITIONS, "per90", "higher", ("headedGoals",), team_dimension="headed_goals_per90"),
    _trait("penalties_won_per90", "Penalties won per 90", "scoring", "output", OUTFIELD_POSITIONS, "per90", "higher", ("penaltyWon",), team_dimension="penalties_won_per90"),
    _trait("offsides_per90", "Offsides per 90", "movement", "style", OUTFIELD_POSITIONS, "per90", "neutral", ("offsides",), embedding=True, team_dimension="offsides_per90", warning="A run-frequency proxy; it is not automatically negative."),

    # Defending and pressing proxies.
    _trait("attacking_third_recoveries_per90", "Attacking-third recoveries per 90", "pressing", "style", OUTFIELD_POSITIONS, "per90", "higher", ("possessionWonAttThird",), embedding=True, team_dimension="attacking_third_recoveries_per90", warning="A high-area recovery proxy, not a complete pressing metric."),
    _trait("tackles_per90", "Tackles per 90", "defending", "style", OUTFIELD_POSITIONS, "per90", "neutral", ("tackles",), embedding=True, team_dimension="tackles_per90"),
    _trait("tackle_success", "Tackle success", "defending", "execution", OUTFIELD_POSITIONS, "fraction", "higher", ("tacklesWon", "tackles"), "tackles", 5, "tackle_execution", team_dimension="tackle_success"),
    _trait("interceptions_per90", "Interceptions per 90", "defending", "style", OUTFIELD_POSITIONS, "per90", "neutral", ("interceptions",), embedding=True, team_dimension="interceptions_per90"),
    _trait("ball_recoveries_per90", "Ball recoveries per 90", "defending", "style", OUTFIELD_POSITIONS, "per90", "neutral", ("ballRecovery",), embedding=True, team_dimension="ball_recoveries_per90"),
    _trait("clearances_per90", "Clearances per 90", "defending", "style", OUTFIELD_POSITIONS, "per90", "neutral", ("clearances",), embedding=True, team_dimension="clearances_per90"),
    _trait("clearance_reliance", "Clearance reliance", "defending", "style", OUTFIELD_POSITIONS, "share", "neutral", ("clearances", "tackles", "interceptions", "ballRecovery"), "minutesPlayed", 450, embedding=True, team_dimension="clearance_reliance"),
    _trait("defensive_blocks_per90", "Defensive blocks per 90", "defending", "style", OUTFIELD_POSITIONS, "per90", "neutral", ("outfielderBlocks",), embedding=True, team_dimension="blocks_per90", warning="Uses outfielderBlocks only; blockedShots is an attacking shot outcome."),
    _trait("defensive_activity_per90", "Defensive activity per 90", "defending", "style", OUTFIELD_POSITIONS, "per90", "neutral", ("tackles", "interceptions", "clearances", "ballRecovery"), embedding=True, team_dimension="defensive_activity_per90", warning="Measures action volume and workload, not defensive quality."),
    _trait("dribbled_past_per90", "Dribbled past per 90", "defending", "risk", OUTFIELD_POSITIONS, "per90", "lower", ("dribbledPast",), team_dimension="dribbled_past_per90"),
    _trait("defensive_errors_per90", "Errors leading to a shot or goal per 90", "defending", "risk", OUTFIELD_POSITIONS, "per90", "lower", ("errorLeadToShot", "errorLeadToGoal"), team_dimension="defensive_errors_per90"),

    # Duels and discipline.
    _trait("duels_per90", "Duels per 90", "duels", "style", OUTFIELD_POSITIONS, "per90", "neutral", ("totalDuelsWon", "duelLost"), embedding=True, team_dimension="duels_per90"),
    _trait("duel_win_rate", "Duel win rate", "duels", "execution", OUTFIELD_POSITIONS, "fraction", "higher", ("totalDuelsWon", "duelLost"), "_total_duels", 10, "duel_execution", team_dimension="duel_win_rate"),
    _trait("ground_duels_per90", "Ground duels per 90", "duels", "style", OUTFIELD_POSITIONS, "per90", "neutral", ("groundDuelsWon", "duelLost", "aerialLost"), embedding=True, team_dimension="ground_duels_per90"),
    _trait("ground_duel_win_rate", "Ground-duel win rate", "duels", "execution", OUTFIELD_POSITIONS, "fraction", "higher", ("groundDuelsWon", "duelLost", "aerialLost"), "_ground_duels", 10, "ground_duel_execution", team_dimension="ground_duel_win_rate"),
    _trait("aerial_duels_per90", "Aerial duels per 90", "aerial", "style", OUTFIELD_POSITIONS, "per90", "neutral", ("aerialDuelsWon", "aerialLost"), embedding=True, team_dimension="aerial_duels_per90"),
    _trait("aerial_duel_win_rate", "Aerial-duel win rate", "aerial", "execution", OUTFIELD_POSITIONS, "fraction", "higher", ("aerialDuelsWon", "aerialLost"), "_aerial_duels", 10, "aerial_execution", team_dimension="aerial_duel_win_rate"),
    _trait("aerial_reliance", "Aerial-duel reliance", "aerial", "style", OUTFIELD_POSITIONS, "share", "neutral", ("aerialDuelsWon", "aerialLost", "totalDuelsWon", "duelLost"), "_total_duels", 10, embedding=True, team_dimension="aerial_reliance"),
    _trait("fouls_per90", "Fouls per 90", "discipline", "style", OUTFIELD_POSITIONS, "per90", "neutral", ("fouls",), embedding=True, team_dimension="fouls_per90"),
    _trait("yellow_cards_per90", "Yellow cards per 90", "discipline", "risk", OUTFIELD_POSITIONS, "per90", "lower", ("yellowCards",), redundancy="discipline", team_dimension="yellow_cards_per90"),
    _trait("dismissals_per90", "Dismissals per 90", "discipline", "risk", OUTFIELD_POSITIONS, "per90", "lower", ("directRedCards", "yellowRedCards"), redundancy="discipline", warning="Combines direct reds and second-yellow dismissals without double-counting redCards."),

    # Physical fields have materially lower competition coverage.
    _trait("distance_covered_per90", "Distance covered per 90", "physical", "physical", OUTFIELD_POSITIONS, "km_per90", "neutral", ("kilometersCovered",), embedding=False, coverage="conditional", warning="Tracking coverage varies by competition."),
    _trait("sprints_per90", "Sprints per 90", "physical", "physical", OUTFIELD_POSITIONS, "per90", "neutral", ("numberOfSprints",), embedding=False, coverage="conditional", warning="Tracking coverage varies by competition."),
    _trait("top_speed", "Top speed", "physical", "physical", OUTFIELD_POSITIONS, "kmh", "higher", ("topSpeed",), "minutesPlayed", 450, coverage="conditional", warning="Tracking coverage varies by competition."),

    # Goalkeeping. Workload and execution are deliberately separated.
    _trait("saves_per90", "Saves per 90", "goalkeeping", "style", ("G",), "per90", "neutral", ("saves",), embedding=True, team_dimension="saves_per90", warning="Primarily a workload measure."),
    _trait("save_percentage", "Save percentage", "goalkeeping", "execution", ("G",), "fraction", "higher", ("saves", "goalsConceded"), "_shots_faced", 10, "shot_stopping", team_dimension="save_percentage"),
    _trait("inside_box_save_rate", "Inside-box save rate", "goalkeeping", "execution", ("G",), "fraction", "higher", ("savedShotsFromInsideTheBox", "goalsConcededInsideTheBox"), "_inside_box_shots_faced", 5, "shot_stopping"),
    _trait("outside_box_save_rate", "Outside-box save rate", "goalkeeping", "execution", ("G",), "fraction", "higher", ("savedShotsFromOutsideTheBox", "goalsConcededOutsideTheBox"), "_outside_box_shots_faced", 5, "shot_stopping"),
    _trait("goals_conceded_per90", "Goals conceded per 90", "goalkeeping", "context", ("G",), "per90", "lower", ("goalsConceded",), searchable=False, warning="Strongly affected by team defending."),
    _trait("high_claims_per90", "High claims per 90", "goalkeeping", "style", ("G",), "per90", "neutral", ("highClaims",), embedding=True, team_dimension="high_claims_per90"),
    _trait("crosses_not_claimed_per90", "Crosses not claimed per 90", "goalkeeping", "risk", ("G",), "per90", "lower", ("crossesNotClaimed",), team_dimension="crosses_not_claimed_per90"),
    _trait("claim_success_proxy", "Claim success proxy", "goalkeeping", "execution", ("G",), "fraction", "higher", ("highClaims", "crossesNotClaimed"), "_claim_events", 5, "claim_execution", warning="Uses recorded claims and crosses-not-claimed; total crosses faced are unavailable."),
    _trait("punch_share", "Punch share of claim actions", "goalkeeping", "style", ("G",), "share", "neutral", ("punches", "highClaims"), "_claim_or_punch", 5, embedding=True, warning="Describes handling preference, not quality."),
    _trait("caught_save_share", "Caught-save share", "goalkeeping", "style", ("G",), "share", "neutral", ("savesCaught", "savesParried"), "_caught_or_parried", 5, embedding=True, team_dimension="caught_save_share"),
    _trait("sweeper_actions_per90", "Sweeper actions per 90", "goalkeeping", "style", ("G",), "per90", "neutral", ("runsOut",), embedding=True, team_dimension="sweeper_actions_per90"),
    _trait("sweeper_success", "Sweeper-action success", "goalkeeping", "execution", ("G",), "fraction", "higher", ("successfulRunsOut", "runsOut"), "runsOut", 5, "sweeper_execution", team_dimension="sweeper_success"),
    _trait("penalty_save_rate", "Penalty save rate", "goalkeeping", "execution", ("G",), "fraction", "higher", ("penaltySave", "penaltyFaced"), "penaltyFaced", 5, "penalty_stopping", coverage="conditional", warning="Shown as low-sample evidence below five penalties faced."),
)


TRAITS_BY_KEY = {trait.key: trait for trait in TRAIT_DEFINITIONS}


TACTICAL_PRESETS: dict[str, dict[str, dict[str, float | str]]] = {
    "shot_stopper": {
        "save_percentage": {"direction": "higher", "weight": 2},
        "inside_box_save_rate": {"direction": "higher", "weight": 2},
        "outside_box_save_rate": {"direction": "higher", "weight": 1},
    },
    "sweeper_keeper": {
        "sweeper_actions_per90": {"direction": "higher", "weight": 2},
        "sweeper_success": {"direction": "higher", "weight": 2},
        "pass_accuracy": {"direction": "higher", "weight": 1},
        "opposition_half_pass_share": {"direction": "higher", "weight": 1},
    },
    "build_up_goalkeeper": {
        "pass_accuracy": {"direction": "higher", "weight": 2},
        "passes_per90": {"direction": "higher", "weight": 1},
        "long_ball_share": {"direction": "lower", "weight": 1},
    },
    "direct_distributor": {
        "long_balls_per90": {"direction": "higher", "weight": 2},
        "long_ball_share": {"direction": "higher", "weight": 1},
        "long_ball_accuracy": {"direction": "higher", "weight": 2},
    },
    "box_commander": {
        "high_claims_per90": {"direction": "higher", "weight": 2},
        "claim_success_proxy": {"direction": "higher", "weight": 2},
        "crosses_not_claimed_per90": {"direction": "lower", "weight": 2},
    },
    "ball_playing_defender": {
        "pass_accuracy": {"direction": "higher", "weight": 2},
        "opposition_half_pass_share": {"direction": "higher", "weight": 1},
        "final_third_passes_per90": {"direction": "higher", "weight": 1},
        "long_ball_accuracy": {"direction": "higher", "weight": 1},
        "defensive_errors_per90": {"direction": "lower", "weight": 2},
    },
    "aggressive_stopper": {
        "tackles_per90": {"direction": "higher", "weight": 2},
        "interceptions_per90": {"direction": "higher", "weight": 2},
        "duel_win_rate": {"direction": "higher", "weight": 2},
        "defensive_errors_per90": {"direction": "lower", "weight": 2},
    },
    "aerial_defender": {
        "aerial_duels_per90": {"direction": "higher", "weight": 2},
        "aerial_duel_win_rate": {"direction": "higher", "weight": 2},
        "clearances_per90": {"direction": "higher", "weight": 1},
        "defensive_blocks_per90": {"direction": "higher", "weight": 1},
    },
    "wide_defender_proxy": {
        "crosses_per90": {"direction": "higher", "weight": 2},
        "final_third_passes_per90": {"direction": "higher", "weight": 1},
        "dribble_attempts_per90": {"direction": "higher", "weight": 1},
        "opposition_half_pass_share": {"direction": "higher", "weight": 1},
    },
    "deep_controller": {
        "passes_per90": {"direction": "higher", "weight": 2},
        "pass_accuracy": {"direction": "higher", "weight": 2},
        "own_half_pass_share": {"direction": "higher", "weight": 1},
        "long_ball_accuracy": {"direction": "higher", "weight": 1},
        "possession_losses_per100_touches": {"direction": "lower", "weight": 2},
    },
    "creative_midfielder": {
        "expected_assists_per90": {"direction": "higher", "weight": 2},
        "key_passes_per90": {"direction": "higher", "weight": 2},
        "big_chances_created_per90": {"direction": "higher", "weight": 2},
        "final_third_passes_per90": {"direction": "higher", "weight": 1},
    },
    "ball_winning_midfielder": {
        "tackles_per90": {"direction": "higher", "weight": 2},
        "interceptions_per90": {"direction": "higher", "weight": 2},
        "ball_recoveries_per90": {"direction": "higher", "weight": 2},
        "duel_win_rate": {"direction": "higher", "weight": 1},
        "yellow_cards_per90": {"direction": "lower", "weight": 1},
    },
    "attacking_third_recovery_midfielder": {
        "attacking_third_recoveries_per90": {"direction": "higher", "weight": 2},
        "defensive_activity_per90": {"direction": "higher", "weight": 1},
        "ball_recoveries_per90": {"direction": "higher", "weight": 1},
    },
    "ball_carrier": {
        "dribble_attempts_per90": {"direction": "higher", "weight": 2},
        "successful_dribbles_per90": {"direction": "higher", "weight": 2},
        "dribble_success": {"direction": "higher", "weight": 1},
        "possession_losses_per100_touches": {"direction": "lower", "weight": 1},
    },
    "penalty_box_striker": {
        "expected_goals_per90": {"direction": "higher", "weight": 2},
        "non_penalty_goals_per90": {"direction": "higher", "weight": 2},
        "box_shot_share": {"direction": "higher", "weight": 2},
        "shots_on_target_per90": {"direction": "higher", "weight": 1},
        "big_chances_missed_per90": {"direction": "lower", "weight": 1},
    },
    "target_forward": {
        "aerial_duels_per90": {"direction": "higher", "weight": 2},
        "aerial_duel_win_rate": {"direction": "higher", "weight": 2},
        "fouls_won_per90": {"direction": "higher", "weight": 1},
        "key_passes_per90": {"direction": "higher", "weight": 1},
    },
    "attacking_third_recovery_forward": {
        "attacking_third_recoveries_per90": {"direction": "higher", "weight": 2},
        "defensive_activity_per90": {"direction": "higher", "weight": 1},
        "tackles_per90": {"direction": "higher", "weight": 1},
    },
    "creator_forward": {
        "expected_assists_per90": {"direction": "higher", "weight": 2},
        "key_passes_per90": {"direction": "higher", "weight": 2},
        "dribble_attempts_per90": {"direction": "higher", "weight": 1},
        "assists_per90": {"direction": "higher", "weight": 1},
    },
    "direct_winger": {
        "dribble_attempts_per90": {"direction": "higher", "weight": 2},
        "successful_dribbles_per90": {"direction": "higher", "weight": 2},
        "crosses_per90": {"direction": "higher", "weight": 1},
        "shots_per90": {"direction": "higher", "weight": 1},
    },
}


def catalogue_dataframe() -> pd.DataFrame:
    """Return a CSV-friendly representation of the audited registry."""
    rows: list[dict[str, object]] = []
    for trait in TRAIT_DEFINITIONS:
        row = asdict(trait)
        row["positions"] = ",".join(trait.positions)
        row["raw_sources"] = ",".join(trait.raw_sources)
        row["presets"] = ",".join(
            name for name, rules in TACTICAL_PRESETS.items() if trait.key in rules
        )
        rows.append(row)
    return pd.DataFrame(rows)


def validate_catalogue() -> None:
    """Fail fast when catalogue keys, directions, or preset references drift."""
    keys = [trait.key for trait in TRAIT_DEFINITIONS]
    if len(keys) != len(set(keys)):
        raise ValueError("Trait catalogue contains duplicate keys")
    allowed_directions = {"higher", "lower", "neutral"}
    invalid = [
        trait.key
        for trait in TRAIT_DEFINITIONS
        if trait.default_direction not in allowed_directions
    ]
    if invalid:
        raise ValueError(f"Traits have invalid directions: {invalid}")
    unknown = sorted(
        {
            key
            for rules in TACTICAL_PRESETS.values()
            for key in rules
            if key not in TRAITS_BY_KEY
        }
    )
    if unknown:
        raise ValueError(f"Presets reference unknown traits: {unknown}")
