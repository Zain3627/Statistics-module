"""Write the two final 2025 (v2) files for player similarity work.

Run from statistics-module after tests/run_2025_experiments.py:
    .venv/bin/python tests/export_final_2025_files.py

1. final_trial_player_embeddings.csv: player metadata plus 16 player
   embeddings (AE3 for outfielders, AE3b for goalkeepers).
2. final_similarity_search_embeddings.csv: the same metadata plus the
   player, T4 team and T4 league embeddings (each 16D, unit length) and score
   weights, ready for tests/try_auto_encoder_similarity.py. Team and league
   vectors belong to the player's club/league for his own position.

Weights are 1/3 each unless a design from the NSGA-II weight optimisation is
chosen (per-position defaults from weight_optimization/summary.json):
    .venv/bin/python tests/export_final_2025_files.py --weights-design 5obj
    .venv/bin/python tests/export_final_2025_files.py --weights-design 3obj --weights-scope single

--center writes final_similarity_search_centered.csv instead (player, team and
league vectors centred on their per-position mean, then L2-normalised; means
in final_similarity_search_centering.json). Weights then come from
weight_optimization_centered[_single]/:
    .venv/bin/python tests/export_final_2025_files.py --center --weights-design 3obj --weights-scope single

--version v3 reads the AE v3 embeddings from data/processed/2025/v3/ and writes
final_trial_player_embeddings_v3.csv and final_similarity_search_embeddings_v3.csv
(or, with --center, final_similarity_search_v3_centered.csv). v3 weights exist only
as one set for all positions on the centred file (weight_optimization_v3_centered_single/):
    .venv/bin/python tests/export_final_2025_files.py --version v3 --center --weights-design 3obj --weights-scope single
"""

import argparse
import json

from pathlib import Path

import numpy as np
import pandas as pd

from statistics_module.team_embedding.search import center_component_embeddings

DATA = Path(__file__).resolve().parents[1] / "data/processed/2025"
METADATA = [
    "player_id", "player_name", "player_position", "team_id", "team_name", "competition", "season_year",
    "minutesPlayed", "appearances", "matchesStarted", "player_date_of_birth", "player_height_cm",
    "player_weight_kg", "player_preferred_foot", "player_country_name", "player_market_value",
]
MODEL_NAMES = {"ae3": "AE3", "ae3b": "AE3b"}


def position_weights(design: str | None, method: str = "shared", scope: str = "per-position",
                     centered: bool = False, version: str = "v2") -> dict[str, dict[str, float]] | None:
    """Weights chosen by weight_optimization (key "ALL" for a single set), or None for 1/3 each."""
    if design is None:
        return None
    folder = "weight_optimization" if scope == "per-position" else "weight_optimization_single"
    if centered:
        folder = folder.replace("weight_optimization", "weight_optimization_centered")
    if version == "v3":
        if scope != "single" or not centered:
            raise ValueError("v3 weights exist only for --weights-scope single on the centred file")
        folder = "weight_optimization_v3_centered_single"
    summary = json.loads((DATA / folder / "summary.json").read_text(encoding="utf-8"))
    if design not in summary["designs"]:
        raise ValueError(f"Design {design!r} not in summary.json; run the weight optimisation first")
    return {position: block["chosen"][method]["weights"]
            for position, block in summary["designs"][design]["positions"].items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Write final 2025 player and similarity-search CSVs")
    parser.add_argument("--weights-design", choices=("3obj", "4obj", "5obj"),
                        help="Use NSGA-II default weights instead of 1/3 each")
    parser.add_argument("--weights-scope", choices=("per-position", "single"), default="per-position",
                        help="Per-position weights, or one set for all positions (weight_optimization_single)")
    parser.add_argument("--center", action="store_true",
                        help="Write final_similarity_search_centered.csv (per-position mean removed, L2-normalised)")
    parser.add_argument("--version", choices=("v2", "v3"), default="v2",
                        help="v3 reads AE v3 embeddings from data/processed/2025/v3/ and writes *_v3 files")
    args = parser.parse_args()
    chosen = position_weights(args.weights_design, scope=args.weights_scope, centered=args.center,
                              version=args.version)
    source = DATA / "v3" if args.version == "v3" else DATA
    suffix = "_v3" if args.version == "v3" else ""
    prepared = pd.read_csv(DATA / "player_prepared.csv", usecols=METADATA)
    players = pd.read_csv(source / "ae3_ae3b_player_embeddings.csv")
    dims = [f"embedding_{i:02d}" for i in range(16)]
    meta = prepared.merge(players[["player_id", "split", "player_model", *dims]], on="player_id", how="inner",
                          validate="one_to_one")
    if len(meta) != len(players) or len(meta) != len(prepared):
        raise ValueError("Every cohort player needs exactly one AE3/AE3b embedding")
    meta["player_model"] = meta.player_model.map(MODEL_NAMES) + (" v3" if args.version == "v3" else "")
    order = METADATA + ["split", "player_model"]
    trial = meta[order + dims].sort_values(["player_position", "player_name"]).reset_index(drop=True)
    trial_name = f"final_trial_player_embeddings{suffix}.csv"
    trial.to_csv(DATA / trial_name, index=False)

    context = pd.read_csv(source / "t4_ae3_ae3b_w1_equal_embeddings.csv")
    team = [f"team_embedding_{i:02d}" for i in range(16)]
    league = [f"league_embedding_{i:02d}" for i in range(16)]
    flags = ["team_profile_complete", "team_position_complete", "league_profile_complete"]
    search = trial.rename(columns=dict(zip(dims, [f"player_embedding_{i:02d}" for i in range(16)]))).merge(
        context[["player_id", "team_id", "competition", *flags, *team, *league]].rename(
            columns={"team_id": "context_team_id", "competition": "context_competition"}),
        on="player_id", how="inner", validate="one_to_one")
    if len(search) != len(trial):
        raise ValueError("Every player needs T4 team and league context")
    if not (search.context_team_id.astype(str).eq(search.team_id.astype(str))
            & search.context_competition.eq(search.competition)).all():
        raise ValueError("Context club/league must be the player's cohort club/league")
    check = context.set_index("player_id").loc[search.player_id, [f"player_embedding_{i:02d}" for i in range(16)]]
    if not np.allclose(check.to_numpy(), search[[f"player_embedding_{i:02d}" for i in range(16)]].to_numpy()):
        raise ValueError("Player vectors differ between the AE3/AE3b file and the T4 context file")
    search = search.drop(columns=["context_team_id", "context_competition"])
    search_name = f"final_similarity_search_embeddings{suffix}.csv"
    if args.center:
        search, centering = center_component_embeddings(search)
        search_name = f"final_similarity_search{suffix}_centered.csv"
        (DATA / f"final_similarity_search{suffix}_centering.json").write_text(json.dumps(centering, indent=2) + "\n")
    search["player_weight"] = search["team_weight"] = search["league_weight"] = 1 / 3
    if chosen is not None and set(chosen) == {"ALL"}:
        chosen = {position: chosen["ALL"] for position in search.player_position.unique()}
    if chosen is not None:
        missing = set(search.player_position) - set(chosen)
        if missing:
            raise ValueError(f"No optimised weights for positions {sorted(missing)}")
        for name in ("player", "team", "league"):
            search[f"{name}_weight"] = search.player_position.map({p: w[name] for p, w in chosen.items()})
        total = search[["player_weight", "team_weight", "league_weight"]].sum(axis=1)
        for name in ("player", "team", "league"):
            search[f"{name}_weight"] /= total
    search.to_csv(DATA / search_name, index=False)
    print(f"{trial_name}: {trial.shape}; {trial.player_model.value_counts().to_dict()}")
    print(f"{search_name}: {search.shape}")


if __name__ == "__main__":
    main()
