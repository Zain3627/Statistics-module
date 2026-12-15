"""Build one season's scouting data from domestic statistics rows (no database, no files).

    rows (one per player/team in the scouting leagues) + positions
      -> team/league profiles -> cohort -> traits -> AE3/AE3b/T4 vectors -> centring

Ported rules (archive/src/statistics_module):
- cohort (data_preparation/domestic_cohort.py): main club = most minutes (then
  appearances, then lowest team id); kept if the club has a team profile, the player
  has a position and at least `min_minutes`;
- traits (feature_pipeline/player_traits.py) pooled within position;
- centring (team_embedding/search.py): per position, subtract the mean of the cohort's
  player vectors and of its clubs' / leagues' vectors (each team and league counted
  once), then L2-normalise;
- stored traits get trait search's zero-shot fix (trait_search/data.py): an outfield
  player with no shots has 0 xG and 0 goals - xG. The encoders see the unfixed traits,
  as in training.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from statistics_module.scouting import encoders
from statistics_module.scouting.catalogue import TRAIT_DEFINITIONS, TRAITS_BY_KEY
from statistics_module.scouting.team_profiles import POSITIONS, TEAM_STYLES, build_profiles, team_styles
from statistics_module.scouting.traits import prepare_player_trait_profiles, robust_scale, shrink_to_cohort

logger = logging.getLogger(__name__)
EMBEDDING_SIZE = 16
ZERO_SHOT_TRAITS = ("expected_goals_per90", "goals_minus_xg_per90")
SAMPLE_COLUMNS = sorted({trait.sample_column for trait in TRAIT_DEFINITIONS} - {"minutesPlayed"})
# Sample counts that sum two statistics (e.g. _aerial_duels) are stored in scouting_players; the others
# are a single statistics column (e.g. totalPasses) and are read from player_competition_season_stats.
STORED_SAMPLE_COLUMNS = [source for source in SAMPLE_COLUMNS if source.startswith("_")]
STATS_SAMPLE_COLUMNS = [source for source in SAMPLE_COLUMNS if not source.startswith("_")]


def sample_column_name(source: str) -> str:
    """_aerial_duels -> sample_aerial_duels, totalPasses -> sample_total_passes."""
    return "sample_" + re.sub(r"(?<!^)(?=[A-Z])", "_", source).lower().strip("_")


@dataclass
class SeasonBuild:
    players: pd.DataFrame          # scouting_players rows (SofaScore ids + competition slug = the stats row's key)
    player_vectors: pd.DataFrame   # player_source_id + e00..e15 (centred)
    team_vectors: pd.DataFrame     # team_source_id, competition, position + e00..e15 (centred)
    league_vectors: pd.DataFrame   # competition, position + e00..e15 (centred)
    cohort_report: pd.DataFrame    # every domestic player: status kept / reason
    profiles: pd.DataFrame         # positional team/league profiles (for inspection)


def main_club_rows(rows: pd.DataFrame) -> pd.DataFrame:
    zero = pd.Series(0, index=rows.index)
    ordered = rows.assign(
        _minutes=pd.to_numeric(rows.get("minutesPlayed", zero), errors="coerce").fillna(0),
        _apps=pd.to_numeric(rows.get("appearances", zero), errors="coerce").fillna(0),
        _team=pd.to_numeric(rows.team_id, errors="coerce"),
    ).sort_values(["player_id", "_minutes", "_apps", "_team"], ascending=[True, False, False, True])
    clubs = ordered.groupby("player_id").competition.transform("size")
    chosen = ordered.drop_duplicates("player_id").copy()
    chosen["domestic_rows"] = clubs.loc[chosen.index].astype(int)
    return chosen.drop(columns=["_minutes", "_apps", "_team"]).reset_index(drop=True)


def build_cohort(rows: pd.DataFrame, positions: dict[str, str], whole: pd.DataFrame,
                 min_minutes: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    players = main_club_rows(rows)
    players["player_position"] = players.player_id.map(positions).where(lambda s: s.isin(POSITIONS))
    teams = whole[whole.entity_type.eq("team")]
    profiled = set(zip(teams.competition, teams.entity_id.astype(str)))
    has_team = pd.Series([(c, str(t)) in profiled for c, t in zip(players.competition, players.team_id)],
                         index=players.index)
    minutes = pd.to_numeric(players.minutesPlayed, errors="coerce").fillna(0)
    status = pd.Series("kept", index=players.index)
    status[~has_team] = "club_without_team_profile"
    status[has_team & minutes.lt(min_minutes)] = "under_min_minutes"
    status[has_team & minutes.ge(min_minutes) & players.player_position.isna()] = "unknown_position"
    report = players[["player_id", "player_name", "team_id", "team_name", "competition", "player_position",
                      "minutesPlayed", "domestic_rows"]].assign(status=status)
    return players.loc[status.eq("kept")].reset_index(drop=True), report


def pooled_level(players: pd.DataFrame, key: str) -> pd.Series:
    trait = TRAITS_BY_KEY[key]
    raw = pd.to_numeric(players[f"raw_{key}"], errors="coerce")
    sample = pd.to_numeric(players.get(trait.sample_column, players["minutesPlayed"]), errors="coerce")
    adjusted = shrink_to_cohort(raw, sample, players, ["player_position"])
    scaled = adjusted.groupby(players["player_position"], dropna=False).transform(robust_scale)
    return 50 + 50 * np.tanh(scaled)


def fix_zero_shot_players(profiles: pd.DataFrame) -> pd.DataFrame:
    profiles = profiles.copy()
    outfield = profiles.player_position.ne("G")
    no_shots = outfield & pd.to_numeric(profiles.get("totalShots"), errors="coerce").eq(0)
    changed = False
    for key in ZERO_SHOT_TRAITS:
        mask = no_shots & profiles[f"raw_{key}"].isna()
        if mask.any():
            profiles.loc[mask, f"raw_{key}"] = 0.0
            changed = True
    if changed:
        for key in ZERO_SHOT_TRAITS:
            profiles[f"trait_level_{key}"] = pooled_level(profiles, key).where(outfield)
    return profiles


def _vector_frame(keys: pd.DataFrame, vectors: np.ndarray) -> pd.DataFrame:
    dims = pd.DataFrame(vectors, columns=[f"e{i:02d}" for i in range(vectors.shape[1])], index=keys.index)
    return pd.concat([keys, dims], axis=1)


def centre(players: pd.DataFrame, player_vectors: np.ndarray, team_rows: pd.DataFrame, team_vectors: np.ndarray,
           league_rows: pd.DataFrame, league_vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per position: subtract the cohort's mean player / club / league vector, then L2-normalise."""
    def normalise(block: np.ndarray, label: str) -> np.ndarray:
        norms = np.linalg.norm(block, axis=1, keepdims=True)
        if not np.isfinite(block).all() or np.any(norms < 1e-8):
            raise ValueError(f"{label} vector equals its position mean; cannot normalise")
        return block / norms

    p_out, t_out, l_out = player_vectors.copy(), team_vectors.copy(), league_vectors.copy()
    team_key = list(zip(team_rows.competition, team_rows.entity_id.astype(str), team_rows.position))
    league_key = list(zip(league_rows.competition, league_rows.position))
    team_index = {key: i for i, key in enumerate(team_key)}
    league_index = {key: i for i, key in enumerate(league_key)}
    for position in POSITIONS:
        members = players.player_position.eq(position).to_numpy()
        if not members.any():
            continue
        cohort = players.loc[members]
        clubs = {team_index[(c, str(t), position)] for c, t in zip(cohort.competition, cohort.team_id)}
        leagues = {league_index[(c, position)] for c in cohort.competition}
        p_mean = player_vectors[members].mean(axis=0)
        t_mean = team_vectors[sorted(clubs)].mean(axis=0)
        l_mean = league_vectors[sorted(leagues)].mean(axis=0)
        p_out[members] = normalise(player_vectors[members] - p_mean, "player")
        t_rows = np.array([key[2] == position for key in team_key])
        l_rows = np.array([key[1] == position for key in league_key])
        t_out[t_rows] = normalise(team_vectors[t_rows] - t_mean, "team")
        l_out[l_rows] = normalise(league_vectors[l_rows] - l_mean, "league")
    return p_out, t_out, l_out


def build_season(rows: pd.DataFrame, positions: dict[str, str], season: int, league_names: dict[str, str],
                 min_minutes: float = 450, excluded_names: dict[str, set[str]] | None = None,
                 scheduled_matches: dict[str, float] | None = None,
                 egyptian_groups: dict[str, float] | None = None, centred: bool = True) -> SeasonBuild:
    rows = rows.copy()
    rows["player_id"] = rows["player_id"].astype("int64").astype(str)
    rows["team_id"] = rows["team_id"].astype("int64").astype(str)
    whole, positional = build_profiles(rows, positions, season, league_names, excluded_names,
                                       scheduled_matches, egyptian_groups)
    kept, report = build_cohort(rows, positions, whole, min_minutes)
    if kept.empty:
        raise ValueError("No player passes the cohort rules (positions loaded? enough minutes?)")
    profiles = prepare_player_trait_profiles(kept, cohort_columns=["player_position"], minimum_minutes=min_minutes)
    if len(profiles) != len(kept):
        raise ValueError("Trait profiles must keep every cohort player")

    # Encoders see the profiles as in training (no zero-shot fix).
    player_vectors = np.zeros((len(profiles), EMBEDDING_SIZE))
    keepers = profiles.player_position.eq("G").to_numpy()
    player_vectors[~keepers] = encoders.encode_players(profiles.loc[~keepers], "ae3")
    player_vectors[keepers] = encoders.encode_players(profiles.loc[keepers], "ae3b")
    team_rows = positional[positional.entity_type.eq("team")].reset_index(drop=True)
    league_rows = positional[positional.entity_type.eq("league")].reset_index(drop=True)
    team_vectors = encoders.encode_teams(team_rows)
    league_vectors = encoders.encode_teams(league_rows)
    if centred:
        player_vectors, team_vectors, league_vectors = centre(
            profiles, player_vectors, team_rows, team_vectors, league_rows, league_vectors)

    stored = fix_zero_shot_players(profiles)
    styles = team_styles(whole)
    stored = stored.merge(styles, on=["competition", "team_id"], how="left", validate="many_to_one")
    columns = {
        "player_source_id": stored.player_id.astype("int64"),
        "team_source_id": stored.team_id.astype("int64"),
        "competition": stored.competition,
        "position": stored.player_position,
        "team_matches_played": stored.team_matches_played,
    }
    columns.update({f"team_style_{style}": stored[f"team_style_{style}"] for style in TEAM_STYLES})
    columns.update({sample_column_name(source): pd.to_numeric(stored.get(source), errors="coerce")
                    for source in STORED_SAMPLE_COLUMNS})
    columns.update({f"raw_{trait.key}": stored[f"raw_{trait.key}"] for trait in TRAIT_DEFINITIONS})
    columns.update({f"trait_level_{trait.key}": stored[f"trait_level_{trait.key}"] for trait in TRAIT_DEFINITIONS})
    out = pd.DataFrame(columns)

    players_frame = _vector_frame(out[["player_source_id"]], player_vectors)
    teams_frame = _vector_frame(pd.DataFrame({"team_source_id": team_rows.entity_id.astype("int64"),
                                              "competition": team_rows.competition,
                                              "position": team_rows.position}), team_vectors)
    leagues_frame = _vector_frame(pd.DataFrame({"competition": league_rows.competition,
                                                "position": league_rows.position}), league_vectors)
    return SeasonBuild(out, players_frame, teams_frame, leagues_frame, report, positional)
