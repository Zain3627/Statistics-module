"""Which catalogue traits the v2 trait search offers, and how they are shown.

The list was agreed trait by trait (see the plan / README "Trait search (v2)"):
seven traits are not searchable, there is no redundancy linking, and "neutral"
catalogue traits are style traits where the coach picks the high or low end.
"""

from __future__ import annotations

from dataclasses import dataclass

from statistics_module.feature_pipeline.trait_catalogue import TRAIT_DEFINITIONS, TraitDefinition

POSITIONS = ("G", "D", "M", "F")
POSITION_NAMES = {"G": "goalkeepers", "D": "defenders", "M": "midfielders", "F": "forwards"}

REMOVED = frozenset({
    "clearance_reliance",
    "aerial_reliance",
    "big_chances_missed_per90",  # kept as a hidden-risk warning only
    "dismissals_per90",
    "top_speed",
    "caught_save_share",
})

SEARCHABLE: tuple[TraitDefinition, ...] = tuple(
    trait for trait in TRAIT_DEFINITIONS if trait.searchable and trait.key not in REMOVED
)
SEARCHABLE_BY_KEY = {trait.key: trait for trait in SEARCHABLE}
ALL_BY_KEY = {trait.key: trait for trait in TRAIT_DEFINITIONS}

# Coach-facing groups used when listing traits (catalogue category -> group).
GROUPS = {
    "possession": "Passing & ball security", "territory": "Passing & ball security",
    "security": "Passing & ball security", "directness": "Distribution & width",
    "distribution": "Distribution & width", "width": "Distribution & width",
    "creation": "Chance creation", "carrying": "Ball carrying",
    "shooting": "Shooting & scoring", "scoring": "Shooting & scoring", "movement": "Shooting & scoring",
    "pressing": "Defending & pressing", "defending": "Defending & pressing",
    "duels": "Duels & aerial", "aerial": "Duels & aerial",
    "discipline": "Discipline & physical", "physical": "Discipline & physical",
    "goalkeeping": "Goalkeeping",
}
GROUP_ORDER = (
    "Passing & ball security", "Distribution & width", "Chance creation", "Ball carrying",
    "Shooting & scoring", "Defending & pressing", "Duels & aerial", "Discipline & physical", "Goalkeeping",
)

# Traits divided by league coverage: a league below the threshold has no usable values.
PHYSICAL_TRAITS = ("distance_covered_per90", "sprints_per90")
PHYSICAL_COVERAGE_THRESHOLD = 0.5

# Unselected traits checked for "hidden risks" (bad when high); flagged in the worst 15% of the position.
HIDDEN_RISKS = {
    "outfield": (
        "possession_losses_per90", "possession_losses_per100_touches", "dispossessed_per90",
        "dribbled_past_per90", "defensive_errors_per90", "yellow_cards_per90", "big_chances_missed_per90",
    ),
    "G": ("possession_losses_per90", "possession_losses_per100_touches", "crosses_not_claimed_per90"),
}
HIDDEN_RISK_PERCENTILE = 85.0

# Strengths and weak points (percentiles in the active view).
ELITE = 90.0
STRONG = 75.0
WEAK = 50.0
WEAKEST_GAP = 30.0
OTHER_ELITE = 90.0       # unchosen traits listed as strengths
OTHER_VERY_WEAK = 10.0   # unchosen traits listed as weak points

# Warnings and outperformance.
LOW_MINUTES = 900
LOW_SAMPLE_ATTEMPTS = 20
OUTPERFORM_GAP = 3.0

# Team style: a style counts for a trait when |Spearman rho| >= LINK_RHO, and a team is
# extreme when it is in the top or bottom TEAM_EXTREME percent of its league.
LINK_RHO = 0.3
TEAM_EXTREME = 20.0


@dataclass(frozen=True)
class ExtraRisk:
    """A risk built from raw counts that are not catalogue traits."""

    key: str
    label: str
    positions: tuple[str, ...]
    bad_when: str   # "high" or "low"
    section: str    # "hidden_risks" or "warnings"
    kind: str       # how the value is written: count, per90, share, starts


EXTRA_RISKS = (
    ExtraRisk("errors_to_goal_per90", "Errors leading to a goal", POSITIONS, "high", "hidden_risks", "count"),
    ExtraRisk("red_cards_per90", "Red cards", POSITIONS, "high", "hidden_risks", "count"),
    ExtraRisk("aerial_lost_per90", "Aerial duels lost", ("D", "F"), "high", "hidden_risks", "per90"),
    ExtraRisk("ground_lost_per90", "Ground duels lost", ("D", "M", "F"), "high", "hidden_risks", "per90"),
    ExtraRisk("team_minutes_share", "Share of team minutes", POSITIONS, "low", "warnings", "share"),
    ExtraRisk("start_share", "Starts", ("D", "M", "F"), "low", "warnings", "starts"),
)


@dataclass(frozen=True)
class TeamStyle:
    key: str
    label: str
    high: str   # phrase when the team is in the top of its league
    low: str    # phrase when it is in the bottom


TEAM_STYLES = (
    TeamStyle("possession", "Possession", "keeps the ball a lot", "has little of the ball"),
    TeamStyle("direct", "Direct play", "plays very direct", "rarely plays long"),
    TeamStyle("pressing", "Pressing", "presses high", "rarely presses high"),
    TeamStyle("attack", "Attack volume", "takes many shots", "takes few shots"),
    TeamStyle("goal_difference", "Goal difference", "dominates its league", "struggles in its league"),
    TeamStyle("shots_faced", "Shots faced", "faces many shots", "faces few shots"),
)

# Words for the attempt counts behind ratio traits ("based on 4 crosses").
SAMPLE_WORDS = {
    "totalPasses": "passes", "touches": "touches", "totalLongBalls": "long balls",
    "totalChippedPasses": "chipped passes", "totalCross": "crosses", "totalContest": "dribble attempts",
    "totalShots": "shots", "tackles": "tackles", "_total_duels": "duels", "_ground_duels": "ground duels",
    "_aerial_duels": "aerial duels", "_shots_faced": "shots on target faced",
    "_inside_box_shots_faced": "inside-box shots faced", "_outside_box_shots_faced": "outside-box shots faced",
    "_claim_events": "claim events", "_claim_or_punch": "claims or punches",
    "_caught_or_parried": "caught or parried saves", "runsOut": "runs out", "penaltyFaced": "penalties faced",
}

UNIT_SUFFIX = {
    "per90": " per 90", "per100": " per 100 touches", "km_per90": " km per 90", "kmh": " km/h",
    "ratio": "", "share": "", "fraction": "",
}


def is_style(trait: TraitDefinition) -> bool:
    return trait.default_direction == "neutral"


def is_ratio(trait: TraitDefinition) -> bool:
    """Ratio traits have their own attempt count (shown, and used for low-sample warnings)."""
    return trait.sample_column != "minutesPlayed"


def traits_for_position(position: str) -> list[TraitDefinition]:
    return [trait for trait in SEARCHABLE if position in trait.positions]


def hidden_risks_for(position: str) -> tuple[str, ...]:
    return HIDDEN_RISKS["G" if position == "G" else "outfield"]


def format_value(trait: TraitDefinition, value: float) -> str:
    """Human-readable raw value with its unit."""
    if value != value:  # NaN
        return "n/a"
    label = trait.label.lower()
    if label.endswith(("per 90", "per 100 touches")):  # the label already names the unit
        return f"{value:.1f}" if trait.unit == "per100" else f"{value:.2f}"
    if trait.unit in {"share", "fraction"}:
        return f"{100 * value:.1f}%"
    if trait.unit == "ratio":
        return f"{value:.3f}"
    if trait.unit == "per100":
        return f"{value:.1f}{UNIT_SUFFIX['per100']}"
    return f"{value:.2f}{UNIT_SUFFIX.get(trait.unit, '')}"
