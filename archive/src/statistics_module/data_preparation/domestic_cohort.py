"""Build the v2 scouting cohort from domestic-league season exports only.

Run from statistics-module (after ``python -m statistics_module.team_embedding``):
    python -m statistics_module.data_preparation.domestic_cohort [--year 2025]

Rules (documented in documentation/AE trials):
- Only the domestic leagues in ``team_embedding.pipeline.DOMESTIC`` are read;
  continental cup statistics are ignored, so a player's profile describes the
  same matches as his team and league profiles.
- One export row per player: the club with the most minutes (then the most
  appearances, then the lowest team ID). That row supplies the statistics,
  team and competition. Players who moved between clubs keep only that row.
- Position: web-app metadata, else the researched ``players_position.csv``.
- Kept players need a G/D/M/F position, >= 450 minutes, and a club with a team
  profile in ``team_league_embedding_data.csv`` ("team information").
Metadata never replaces the historical club, name or statistics.
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from statistics_module.data_preparation.csv_data import save_csv
from statistics_module.feature_pipeline.player_traits import prepare_player_trait_profiles
from statistics_module.team_embedding.pipeline import DOMESTIC

POSITIONS = ("G", "D", "M", "F")
MINIMUM_MINUTES = 450
METADATA_COLUMNS = [
    "player_date_of_birth", "player_height_cm", "player_weight_kg", "player_preferred_foot",
    "player_country_name", "player_market_value", "player_contract_until_timestamp",
]


def season_label(year: int) -> str:
    return f"{year % 100:02d}_{(year + 1) % 100:02d}"


def load_domestic_rows(module_root: Path, year: int) -> pd.DataFrame:
    with (module_root / "config/competitions.toml").open("rb") as stream:
        config = tomllib.load(stream)
    settings = config["settings"]
    frames = []
    for competition in config["competitions"]:
        if competition["slug"] not in DOMESTIC:
            continue
        path = module_root / settings["data_dir"] / competition["slug"] / settings["player_statistics_filename"].format(
            file_prefix=competition["file_prefix"], season=season_label(year),
        )
        frame = pd.read_csv(path, dtype={"player_id": str, "team_id": str}).copy()
        frame["competition"] = competition["slug"]
        frames.append(frame)
    if {frame.competition.iloc[0] for frame in frames} != DOMESTIC:
        raise ValueError("Every domestic league needs a season export")
    return pd.concat(frames, ignore_index=True)


def main_club_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Keep each player's row with the most minutes, then appearances, then lowest team ID."""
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


def resolve_positions(players: pd.DataFrame, metadata: pd.DataFrame, supplement: pd.DataFrame) -> pd.Series:
    def clean(frame: pd.DataFrame) -> pd.Series:
        values = frame.drop_duplicates("player_id", keep="last").set_index("player_id").player_position
        values = values.astype(str).str.strip().str.upper()
        return values.where(values.isin(POSITIONS))
    known = clean(metadata).combine_first(clean(supplement))
    return players.player_id.map(known)


def build_cohort(module_root: Path, year: int, web_metadata: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = load_domestic_rows(module_root, year)
    players = main_club_rows(rows)
    metadata = pd.read_csv(web_metadata, dtype={"player_id": str})
    supplement = pd.read_csv(module_root / "data/processed" / str(year) / "players_position.csv", dtype={"player_id": str})
    players["player_position"] = resolve_positions(players, metadata, supplement)
    descriptive = metadata.drop_duplicates("player_id", keep="last").set_index("player_id")[METADATA_COLUMNS]
    players = players.join(descriptive, on="player_id")
    players["season_year"] = year
    teams = pd.read_csv(module_root / "data/processed" / str(year) / "team_league_embedding_data.csv",
                        dtype={"entity_id": str})
    profiled = set(zip(teams.loc[teams.entity_type.eq("team"), "competition"],
                       teams.loc[teams.entity_type.eq("team"), "entity_id"]))
    has_team = pd.Series([(c, t) in profiled for c, t in zip(players.competition, players.team_id)], index=players.index)
    minutes = pd.to_numeric(players.minutesPlayed, errors="coerce").fillna(0)
    reason = pd.Series("kept", index=players.index)
    reason[~has_team] = "club_without_team_profile"
    reason[has_team & minutes.lt(MINIMUM_MINUTES)] = "under_450_minutes"
    reason[has_team & minutes.ge(MINIMUM_MINUTES) & players.player_position.isna()] = "unknown_position"
    report = players[["player_id", "player_name", "team_id", "team_name", "competition", "player_position",
                      "minutesPlayed", "domestic_rows"]].assign(status=reason)
    return players.loc[reason.eq("kept")].reset_index(drop=True), report


def main() -> None:
    module_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--web-metadata", type=Path, default=module_root.parent / "web-app/data/teams_players.csv")
    args = parser.parse_args()
    kept, report = build_cohort(module_root, args.year, args.web_metadata)
    destination = module_root / "data/processed" / str(args.year)
    profiles = prepare_player_trait_profiles(kept, cohort_columns=["player_position"], minimum_minutes=MINIMUM_MINUTES)
    if len(profiles) != len(kept):
        raise ValueError("Trait profiles must keep every cohort player")
    save_csv(kept, destination / "player_prepared.csv")
    save_csv(profiles, destination / "player_trait_profiles.csv")
    save_csv(report, destination / "cohort_report.csv")
    print(report.status.value_counts().to_string())
    print(profiles.groupby(["competition", "player_position"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
