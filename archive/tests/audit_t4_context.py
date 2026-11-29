"""Before/after missing-data audit of the T4 team/league context and T4+AE3 CSV.

Usage (from statistics-module):
    .venv/bin/python tests/audit_t4_context.py \
        data/processed/2025/pre_missing_data_fix data/processed/2025

Each directory must hold ``team_league_position_embedding_data.csv``,
``t4_settings.json`` and ``t4_ae3_embeddings.csv``. Nothing is written.
Top-10 diagnostics use the AE3 test players as queries and candidates (the
cohort used in the AE trial reports); they are not similarity accuracy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from statistics_module.team_embedding.features import FEATURES  # noqa: E402
from statistics_module.team_embedding.search import context_similar_players  # noqa: E402

WATCH = ("expected_goals_per_match", "goals_relative_to_expected_goals", "expected_assists_per_match")


def load(directory: Path) -> dict:
    return {
        "profiles": pd.read_csv(directory / "team_league_position_embedding_data.csv", dtype={"entity_id": str}),
        "settings": json.loads((directory / "t4_settings.json").read_text()),
        "context": pd.read_csv(directory / "t4_ae3_embeddings.csv", dtype={"team_id": str}),
    }


def top10(context: pd.DataFrame) -> dict[int, list[int]]:
    test = context.loc[context.split.eq("test")]
    return {
        int(pid): context_similar_players(test, int(pid), limit=10).player_id.astype(int).tolist()
        for pid in test.player_id
    }


def summarize(data: dict) -> dict:
    profiles = data["profiles"]
    teams = profiles.loc[profiles.entity_type.eq("team")]
    clubs = teams.drop_duplicates(["competition", "entity_id"])
    context = data["context"]
    retrieval = data["settings"].get("ae3_equal_weight_retrieval", {})
    blanks = {
        feature: profiles.loc[profiles.position.isin(["D", "M", "F"]), feature].isna().sum()
        for feature in WATCH
    }
    outfield = profiles.loc[profiles.position.isin(["D", "M", "F"]), FEATURES]
    return {
        "unknown-position players (team rows)": int(clubs.missing_position_players.sum()),
        "unknown-position minutes": float(clubs.missing_position_minutes.sum()),
        "team rows position_complete": f"{teams.position_complete.mean():.1%}",
        "team rows profile_complete": f"{teams.profile_complete.mean():.1%}",
        "league rows position_complete": f"{profiles.loc[profiles.entity_type.eq('league')].position_complete.mean():.1%}",
        **{f"blank D/M/F {name}": int(count) for name, count in blanks.items()},
        "D/M/F rows with any blank (excl. GK-only features)": int(
            outfield.drop(columns=[c for c in outfield if outfield[c].isna().all()]).isna().any(axis=1).sum()
        ),
        "T4 test reconstruction loss": round(data["settings"]["test_loss"], 6),
        "T4+AE3 rows": len(context),
        "T4+AE3 team_position_complete": f"{context.team_position_complete.mean():.1%}",
        "T4+AE3 league_profile_complete": f"{context.league_profile_complete.mean():.1%}",
        "coverage (all splits)": {
            key: sum(split.get(key, 0) for split in retrieval.get("coverage_by_split", {}).values())
            for key in ("matched", "no_domestic_source", "ambiguous_domestic_club", "missing_team_or_league_profile")
        },
        "test same-league top-10 share": f"{retrieval.get('same_league_top10_share', float('nan')):.2%}",
        "test same-team top-10 share": f"{retrieval.get('same_team_top10_share', float('nan')):.2%}",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    before, after = load(args.before), load(args.after)
    left, right = summarize(before), summarize(after)
    width = max(map(len, left))
    print(f"{'metric':<{width}}  before  ->  after")
    for key in left:
        print(f"{key:<{width}}  {left[key]}  ->  {right[key]}")
    old, new = top10(before["context"]), top10(after["context"])
    shared = sorted(set(old) & set(new))
    overlap = sum(len(set(old[p]) & set(new[p])) / 10 for p in shared) / max(len(shared), 1)
    print(f"\nTest-only top-10 overlap, before vs after ({len(shared)} shared queries): {overlap:.1%}")


if __name__ == "__main__":
    main()
