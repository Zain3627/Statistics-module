"""Inspect player AE or self-contained AE3/team/league embedding CSVs.

Example: .venv/bin/python tests/try_auto_encoder_similarity.py \
    data/processed/2025/ae3_player_embeddings.csv --query-split test
Example: .venv/bin/python tests/try_auto_encoder_similarity.py \
    data/processed/2025/t4_ae3_w2_player_priority_embeddings.csv
Example: .venv/bin/python tests/try_auto_encoder_similarity.py \
    data/processed/2025/final_similarity_search_embeddings.csv --player-id 750 --weights 0.55,0.45,0
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from statistics_module.auto_encoder.search import similar_players
from statistics_module.team_embedding.search import context_similar_players


def prompt_player_id(choices: pd.DataFrame) -> int:
    while True:
        query = input("Enter player ID or part of the player's name: ").strip()
        if not query:
            print("Enter a player ID or name from the selected query split.")
            continue
        if query.isdecimal():
            matches = choices.loc[choices["player_id"].eq(int(query))]
            if len(matches) == 1:
                return int(query)
            print(f"Player {query} is not in the selected query split. Choose a displayed player, or omit --query-split to search any player.")
            continue
        matches = choices[choices["player_name"].str.contains(query, case=False, regex=False, na=False)]
        if len(matches) == 1:
            return int(matches.iloc[0]["player_id"])
        if matches.empty:
            print(f"No player matching {query!r} is in the selected query split.")
        else:
            print("More than one player matched; enter a player ID:")
            print(matches[["player_id", "player_name", "player_position", "split"]].head(30).to_string(index=False))


def inspect_player(data: pd.DataFrame, args: argparse.Namespace, parser: argparse.ArgumentParser,
                   *, with_context: bool) -> None:
    if args.entity_id or args.competition or args.position or args.entity_type:
        parser.error("--entity-id/--competition/--position/--entity-type are for team/league rows only")
    if args.common_test:
        if args.query_split not in (None, "test") or args.candidate_split not in (None, "test"):
            parser.error("--common-test requires test-only queries and candidates")
        if not with_context:
            if "common_test" not in data:
                parser.error("Player CSV has no common_test cohort marker; rerun 2025 experiments")
            data = data.loc[data.common_test.eq(True)].copy()
        else:
            data = data.loc[data.split.eq("test")].copy()
        args.query_split = args.candidate_split = "test"
    choices = data if args.query_split is None else data.loc[data.split.eq(args.query_split)]
    if choices.empty:
        parser.error("No players in the selected query split")
    if args.player_id is None:
        print("Sample query players:")
        print(choices[["player_id", "player_name", "player_position", "split"]].head(15).to_string(index=False))
        player_id = prompt_player_id(choices)
    else:
        player_id = args.player_id
        if not choices.player_id.eq(player_id).any():
            parser.error(f"Player {player_id} is not in this CSV's selected query split")
    player = data.loc[data.player_id.eq(player_id)]
    if with_context:
        print("Reference (historical domestic context):")
        print(player[["player_id", "player_name", "player_position", "team_name", "competition", "split"]].to_string(index=False))
        print("Weights (player/team/league):", *(float(player.iloc[0][f"{name}_weight"]) for name in ("player", "team", "league")))
        same_foot = "player_preferred_foot" in data and not args.any_foot
        result = context_similar_players(data, player_id, limit=args.limit,
                                         query_split=args.query_split, candidate_split=args.candidate_split,
                                         same_foot_for_defenders=same_foot)
        columns = ["player_id", "player_name", "team_name", "competition",
                   "player_cosine", "team_cosine", "league_cosine", "similarity_score"]
        if "player_preferred_foot" in result:
            columns.insert(4, "player_preferred_foot")
        print(result[columns].to_string(index=False))
        print("Defender foot filter:", result.attrs.get("foot_filter", "off"))
        print("Score is the weighted sum of three separate cosine similarities; no vectors are summed.")
        print("Players from the query's own club are excluded.")
        print("Only context-eligible AE3 players appear here; the default gallery includes train, validation and test splits.")
        print("Use --query-split test --candidate-split test to reproduce test-only comparisons; these rankings are not labelled similarity accuracy.")
    else:
        reference_columns = ["player_id", "player_name", "player_position", "domestic_league", "split"]
        print("Reference:", player[[column for column in reference_columns if column in player]].to_string(index=False))
        result = similar_players(data, player_id, limit=args.limit,
                                 query_split=args.query_split, candidate_split=args.candidate_split)
        columns = ["player_id", "player_name", "team_name", "player_position", "domestic_league", "split", "cosine_similarity"]
        print(result[[column for column in columns if column in result]].to_string(index=False))
        print("Cosine is embedding proximity, not a probability or expert similarity rating.")


def inspect_team(data: pd.DataFrame, args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.player_id is not None:
        parser.error("Use --entity-id, not --player-id, with team/league embeddings")
    subset = data
    for field, value in (("entity_type", args.entity_type), ("competition", args.competition),
                         ("position", args.position), ("entity_id", args.entity_id)):
        if value is not None:
            subset = subset.loc[subset[field].astype(str).eq(value)]
    if args.query_split:
        subset = subset.loc[subset.split.eq(args.query_split)]
    if not len(subset):
        parser.error("No team/league profile matches that entity, position, competition and split")
    if len(subset) > 1 and args.entity_id is None:
        print("Sample entities (choose one using --entity-id, --competition, --position, --entity-type):")
        print(subset[["entity_type", "entity_id", "entity_name", "competition", "position", "split"]].head(15).to_string(index=False))
        parser.error("Team/league queries require a unique entity; add filters")
    if len(subset) != 1:
        parser.error("Ambiguous entity; specify --competition and --position")
    query = subset.iloc[0]
    gallery = data.loc[data.entity_type.eq(query.entity_type) & data.position.eq(query.position)
                       & ~((data.entity_id.eq(query.entity_id)) & data.competition.eq(query.competition))].copy()
    if args.candidate_split:
        gallery = gallery.loc[gallery.split.eq(args.candidate_split)]
    dims = sorted(col for col in data if col.startswith("embedding_"))
    if not dims or data[dims].isna().any().any():
        parser.error("Team/league embedding CSV needs finite embedding_* columns")
    reference = query[dims].to_numpy(dtype=float)
    vectors = gallery[dims].to_numpy(dtype=float)
    if not np.isfinite(reference).all() or not np.isfinite(vectors).all() or not np.isclose(np.linalg.norm(reference), 1, atol=1e-3) or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-3):
        parser.error("Team/league vectors must be unit-normalized")
    gallery["cosine_similarity"] = vectors @ reference
    gallery = gallery.sort_values("cosine_similarity", ascending=False).head(args.limit)
    print("Reference:", query[["entity_type", "entity_id", "entity_name", "competition", "position", "split"]].to_dict())
    print(gallery[["entity_id", "entity_name", "competition", "position", "split", "cosine_similarity"]].to_string(index=False))
    print("This compares saved team/league vectors only, without AE3 player similarity.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Explore player, context, or team/league embedding CSVs")
    parser.add_argument("csv", type=Path)
    parser.add_argument("--player-id", type=int)
    parser.add_argument("--query-split", choices=("train", "validation", "test"))
    parser.add_argument("--candidate-split", choices=("train", "validation", "test"))
    parser.add_argument("--common-test", action="store_true", help="Compare only the shared 163 held-out players (player or T/W CSV)")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--any-foot", action="store_true",
                        help="Do not restrict defender results to the query's preferred foot")
    parser.add_argument("--entity-id", help="Team ID or league slug (team/league embedding CSVs)")
    parser.add_argument("--entity-type", choices=("team", "league"))
    parser.add_argument("--competition", help="Competition slug for a team/league profile")
    parser.add_argument("--position", choices=("ALL", "G", "D", "M", "F"))
    parser.add_argument("--weights", help="Override player,team,league score weights for every row, e.g. 0.55,0.45,0")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    data = pd.read_csv(args.csv, dtype={"entity_id": str})
    if args.weights is not None:
        if "player_embedding_00" not in data:
            parser.error("--weights needs a player/team/league context CSV")
        try:
            weights = [float(value) for value in args.weights.split(",")]
        except ValueError:
            parser.error("--weights must be three numbers, e.g. 0.55,0.45,0")
        if len(weights) != 3 or any(not np.isfinite(w) or w < 0 for w in weights) or sum(weights) <= 0:
            parser.error("--weights must be three finite nonnegative numbers that are not all zero")
        for name, weight in zip(("player", "team", "league"), weights):
            data[f"{name}_weight"] = weight / sum(weights)
    if "player_embedding_00" in data:
        inspect_player(data, args, parser, with_context=True)
    elif "embedding_00" in data and "player_id" in data:
        inspect_player(data, args, parser, with_context=False)
    elif "embedding_00" in data and "entity_type" in data:
        inspect_team(data, args, parser)
    else:
        parser.error("Expected player, context, or team/league *embeddings* CSV; precomputed recommendations CSVs are not accepted")


if __name__ == "__main__":
    main()
