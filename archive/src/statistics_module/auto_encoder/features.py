"""The 70 manually approved outfield traits (order is part of the model contract)."""

from dataclasses import dataclass

TRAITS = tuple("""
passes_per90 touches_per90 passes_per_touch own_half_pass_share
opposition_half_pass_share opposition_half_passes_per90 final_third_passes_per90
final_third_pass_share pass_accuracy possession_losses_per90
possession_losses_per100_touches dispossessed_per90 long_balls_per90
long_ball_share long_ball_accuracy chipped_passes_per90 chipped_pass_share
chipped_pass_accuracy crosses_per90 crossing_share cross_accuracy
key_passes_per90 big_chances_created_per90 expected_assists_per90 assists_per90
dribble_attempts_per90 successful_dribbles_per90 dribble_success
dribble_reliance fouls_won_per90 shots_per90 shots_on_target_per90
shot_accuracy expected_goals_per90 expected_goals_per_shot goals_per90
non_penalty_goals_per90 goals_minus_xg_per90 goal_conversion
inside_box_shots_per90 outside_box_shots_per90 box_shot_share
big_chances_missed_per90 headed_goals_per90 penalties_won_per90
offsides_per90 attacking_third_recoveries_per90 tackles_per90
tackle_success interceptions_per90 ball_recoveries_per90 clearances_per90
clearance_reliance defensive_blocks_per90 defensive_activity_per90
dribbled_past_per90 defensive_errors_per90 duels_per90 duel_win_rate
ground_duels_per90 ground_duel_win_rate aerial_duels_per90
aerial_duel_win_rate aerial_reliance fouls_per90 yellow_cards_per90
dismissals_per90 distance_covered_per90 sprints_per90 top_speed
""".split())

PHYSICAL = ("distance_covered_per90", "sprints_per90", "top_speed")
POSITIONS = ("D", "M", "F")

# AE3b: goalkeeper traits from the catalogue (order is part of the model
# contract). goals_conceded_per90 is excluded: the catalogue marks it as
# non-searchable team context, which T4's goalkeeper-position rows supply.
GK_TRAITS = tuple("""
passes_per90 touches_per90 passes_per_touch own_half_pass_share
opposition_half_pass_share opposition_half_passes_per90 final_third_passes_per90
final_third_pass_share pass_accuracy possession_losses_per90
possession_losses_per100_touches long_balls_per90 long_ball_share
long_ball_accuracy chipped_passes_per90 chipped_pass_share chipped_pass_accuracy
saves_per90 save_percentage inside_box_save_rate outside_box_save_rate
high_claims_per90 crosses_not_claimed_per90 claim_success_proxy punch_share
caught_save_share sweeper_actions_per90 sweeper_success penalty_save_rate
""".split())
# Ratios that are blank when the goalkeeper had no opportunity (for example no
# penalties faced). Like AE3's physical blanks, they get the training median,
# an availability input and no reconstruction loss instead of a zero.
GK_MASKED = ("claim_success_proxy", "punch_share", "caught_save_share",
             "sweeper_success", "penalty_save_rate")
EXPERIMENTS = ("ae0a", "ae0b", "ae1", "ae2", "ae3", "ae3b")


@dataclass(frozen=True)
class ExperimentSpec:
    """Traits, eligible positions and masked (availability-tracked) traits."""

    traits: tuple[str, ...]
    positions: tuple[str, ...]
    masked: tuple[str, ...]

    @property
    def raw_columns(self) -> list[str]:
        return [f"raw_{name}" for name in self.traits]


OUTFIELD = ExperimentSpec(TRAITS, POSITIONS, PHYSICAL)
GOALKEEPER = ExperimentSpec(GK_TRAITS, ("G",), GK_MASKED)


def spec_for(experiment: str) -> ExperimentSpec:
    if experiment not in EXPERIMENTS:
        raise ValueError(f"Experiment must be one of {', '.join(EXPERIMENTS)}")
    return GOALKEEPER if experiment == "ae3b" else OUTFIELD


def feature_columns(experiment: str) -> list[str]:
    spec = spec_for(experiment)
    raw = spec.raw_columns
    return raw if experiment in {"ae0a", "ae1"} else raw + [f"trait_level_{name}" for name in spec.traits]


# AE v3: trait groups for group-balanced reconstruction. Every group counts
# equally in the loss, so a 3-trait group (wide play) weighs as much as a
# 16-trait group (shooting). Each trait belongs to exactly one group.
TRAIT_GROUPS = {
    "passing": ("passes_per90", "touches_per90", "passes_per_touch", "own_half_pass_share",
                "opposition_half_pass_share", "opposition_half_passes_per90", "final_third_passes_per90",
                "final_third_pass_share", "pass_accuracy"),
    "ball_security": ("possession_losses_per90", "possession_losses_per100_touches", "dispossessed_per90"),
    "long_passing": ("long_balls_per90", "long_ball_share", "long_ball_accuracy", "chipped_passes_per90",
                     "chipped_pass_share", "chipped_pass_accuracy"),
    "wide_play": ("crosses_per90", "crossing_share", "cross_accuracy"),
    "creating": ("key_passes_per90", "big_chances_created_per90", "expected_assists_per90", "assists_per90"),
    "carrying": ("dribble_attempts_per90", "successful_dribbles_per90", "dribble_success", "dribble_reliance",
                 "fouls_won_per90"),
    "shooting": ("shots_per90", "shots_on_target_per90", "shot_accuracy", "expected_goals_per90",
                 "expected_goals_per_shot", "goals_per90", "non_penalty_goals_per90", "goals_minus_xg_per90",
                 "goal_conversion", "inside_box_shots_per90", "outside_box_shots_per90", "box_shot_share",
                 "big_chances_missed_per90", "headed_goals_per90", "penalties_won_per90", "offsides_per90"),
    "defending": ("attacking_third_recoveries_per90", "tackles_per90", "tackle_success", "interceptions_per90",
                  "ball_recoveries_per90", "clearances_per90", "clearance_reliance", "defensive_blocks_per90",
                  "defensive_activity_per90", "dribbled_past_per90", "defensive_errors_per90"),
    "duels_discipline": ("duels_per90", "duel_win_rate", "ground_duels_per90", "ground_duel_win_rate",
                         "aerial_duels_per90", "aerial_duel_win_rate", "aerial_reliance", "fouls_per90",
                         "yellow_cards_per90", "dismissals_per90"),
    "physical": PHYSICAL,
}
GK_TRAIT_GROUPS = {
    "distribution": ("passes_per90", "touches_per90", "passes_per_touch", "own_half_pass_share",
                     "opposition_half_pass_share", "opposition_half_passes_per90", "final_third_passes_per90",
                     "final_third_pass_share", "pass_accuracy"),
    "ball_security": ("possession_losses_per90", "possession_losses_per100_touches"),
    "long_passing": ("long_balls_per90", "long_ball_share", "long_ball_accuracy", "chipped_passes_per90",
                     "chipped_pass_share", "chipped_pass_accuracy"),
    "shot_stopping": ("saves_per90", "save_percentage", "inside_box_save_rate", "outside_box_save_rate",
                      "penalty_save_rate", "caught_save_share"),
    "claiming": ("high_claims_per90", "crosses_not_claimed_per90", "claim_success_proxy", "punch_share"),
    "sweeping": ("sweeper_actions_per90", "sweeper_success"),
}


def trait_group_indices(experiment: str) -> list[list[int]]:
    """Group membership as positions in the experiment's trait order (one block of traits)."""
    spec = spec_for(experiment)
    groups = GK_TRAIT_GROUPS if spec is GOALKEEPER else TRAIT_GROUPS
    order = {name: index for index, name in enumerate(spec.traits)}
    members = [name for group in groups.values() for name in group]
    if sorted(members) != sorted(spec.traits) or len(members) != len(set(members)):
        raise ValueError("Trait groups must cover every trait exactly once")
    return [[order[name] for name in group] for group in groups.values()]
