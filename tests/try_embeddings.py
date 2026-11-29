"""Try any embedding file: pick a player, list the most similar players of his position.

    .venv/bin/python tests/try_embeddings.py tests/2025_AE_tests/final_similarity_search_v3_centered.csv
    .venv/bin/python tests/try_embeddings.py tests/2025_AE_tests/final_trial_player_embeddings_v3.csv --player Pedri
    .venv/bin/python tests/try_embeddings.py tests/2025_AE_tests/ae3_player_embeddings.csv --player 992587
    .venv/bin/python tests/try_embeddings.py data/processed/2026 --player Haaland --weights 0.5,0.3,0.2

Accepted inputs:
- a CSV with one vector per player (columns embedding_00.. or e00..): ranks by that cosine;
- a CSV with player_embedding_*, team_embedding_* and league_embedding_* columns (the
  final similarity-search files): ranks by w_player·cos + w_team·cos + w_league·cos;
- a scouting output folder (data/processed/<season>/ from the scouting pipeline): the
  same three-part score from its player, team and league embedding files.

Weights: --weights, else the file's player/team/league_weight columns, else the fixed
weights of the database search (0.3823, 0.3873, 0.2304). Candidates are players of the
same position; the query's own club is excluded unless --include-own-club.
Without --player the script asks for a name or id.
"""

from __future__ import annotations

import argparse
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from statistics_module.search.similarity import context_similar_players

DEFAULT_WEIGHTS = (0.3823, 0.3873, 0.2304)
COMPONENTS = ("player", "team", "league")


def plain(text) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", str(text)) if not unicodedata.combining(c)).casefold()


def block(frame: pd.DataFrame, prefix: str) -> list[str]:
    columns = sorted(c for c in frame.columns if c.startswith(prefix) and c[len(prefix):].isdigit())
    return columns


def load_scouting_folder(folder: Path) -> pd.DataFrame:
    """data/processed/<season>/ -> one table with names and the three vectors per player."""
    players = pd.read_csv(folder / "scouting_players.csv",
                          usecols=["player_source_id", "team_source_id", "competition", "position", "minutes_played"])
    names = pd.read_csv(folder / "cohort_report.csv", usecols=["player_id", "player_name", "team_name"])
    vectors = pd.read_csv(folder / "player_embeddings.csv")
    teams = pd.read_csv(folder / "team_embeddings.csv")
    leagues = pd.read_csv(folder / "league_embeddings.csv")
    dims = block(vectors, "e")
    table = (players.rename(columns={"player_source_id": "player_id", "team_source_id": "team_id",
                                     "position": "player_position", "minutes_played": "minutesPlayed"})
             .merge(names, on="player_id", how="left")
             .merge(vectors.rename(columns={"player_source_id": "player_id",
                                            **{d: f"player_embedding_{d[1:]}" for d in dims}}), on="player_id")
             .merge(teams.rename(columns={"team_source_id": "team_id", "position": "player_position",
                                          **{d: f"team_embedding_{d[1:]}" for d in dims}}),
                    on=["team_id", "competition", "player_position"])
             .merge(leagues.rename(columns={"position": "player_position",
                                            **{d: f"league_embedding_{d[1:]}" for d in dims}}),
                    on=["competition", "player_position"]))
    return table


def load(path: Path) -> tuple[pd.DataFrame, str]:
    """(table, kind) where kind is 'context' (three vectors) or 'single' (one vector)."""
    if path.is_dir():
        return load_scouting_folder(path), "context"
    data = pd.read_csv(path)
    if block(data, "player_embedding_") and block(data, "team_embedding_") and block(data, "league_embedding_"):
        return data, "context"
    single = block(data, "embedding_") or block(data, "e")
    if not single:
        raise SystemExit(f"{path} has no embedding columns (embedding_00.., e00.. or player/team/league_embedding_..)")
    return data.rename(columns={c: f"embedding_{c.removeprefix('embedding_').removeprefix('e')}" for c in single}), "single"


def choose_player(data: pd.DataFrame, query: str | None) -> int:
    while True:
        query = query or input("Player name or id: ").strip()
        if query.isdigit() and data.player_id.eq(int(query)).any():
            return int(query)
        words = plain(query).split()
        names = data.player_name.map(plain)
        matches = data[names.map(lambda name: all(w in name for w in words))]
        exact = matches[names.loc[matches.index].eq(" ".join(words))]
        if len(exact) == 1:
            matches = exact
        if len(matches) == 1:
            return int(matches.player_id.iloc[0])
        if matches.empty:
            print(f"No player matches {query!r}.")
        else:
            columns = [c for c in ("player_id", "player_name", "team_name", "player_position", "competition") if c in matches]
            print("Several players match; enter an id:")
            print(matches[columns].head(30).to_string(index=False))
        query = None
        if not sys.stdin.isatty():
            raise SystemExit("No unique player; pass --player with an id.")


def single_vector_search(data: pd.DataFrame, player_id: int, limit: int, exclude_own_club: bool) -> pd.DataFrame:
    dims = block(data, "embedding_")
    query = data.loc[data.player_id.eq(player_id)].iloc[0]
    candidates = data[data.player_position.eq(query.player_position) & data.player_id.ne(player_id)].copy()
    if exclude_own_club and "team_id" in data:
        candidates = candidates[candidates.team_id.astype(str).ne(str(query.team_id))]
    vectors = candidates[dims].to_numpy(dtype=float)
    reference = query[dims].to_numpy(dtype=float)
    candidates["similarity_score"] = vectors @ reference / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(reference))
    return candidates.sort_values(["similarity_score", "player_id"], ascending=[False, True]).head(limit)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="embedding CSV, or a data/processed/<season>/ folder")
    parser.add_argument("--player", help="player id or (part of a) name; asked when omitted")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--weights", help="player,team,league weights for three-part files, e.g. 0.5,0.3,0.2")
    parser.add_argument("--include-own-club", action="store_true", help="also list players of the query's club")
    args = parser.parse_args(argv)

    data, kind = load(args.source)
    player_id = choose_player(data, args.player)
    query = data.loc[data.player_id.eq(player_id)].iloc[0]
    print(f"\n{query.player_name} — {query.get('team_name', '')} ({query.player_position}, "
          f"{query.get('competition', '')}) · {kind} embeddings from {args.source}")

    if kind == "single":
        results = single_vector_search(data, player_id, args.limit, not args.include_own_club)
        columns = ["player_name", "team_name", "competition", "similarity_score"]
    else:
        data = data.copy()
        if args.weights:
            weights = [float(w) for w in args.weights.split(",")]
            if len(weights) != 3 or sum(weights) <= 0 or min(weights) < 0:
                parser.error("--weights needs three non-negative numbers, e.g. 0.5,0.3,0.2")
            weights = [w / sum(weights) for w in weights]
        elif {"player_weight", "team_weight", "league_weight"} <= set(data):
            weights = None
        else:
            weights = list(DEFAULT_WEIGHTS)
        if weights is not None:
            for name, value in zip(COMPONENTS, weights):
                data[f"{name}_weight"] = value
        if "split" not in data:
            data["split"] = "all"
        used = data.loc[data.player_id.eq(player_id), ["player_weight", "team_weight", "league_weight"]].iloc[0]
        print("weights: " + ", ".join(f"{n} {w:.3f}" for n, w in zip(COMPONENTS, used)))
        results = context_similar_players(data, player_id, limit=args.limit, exclude_own_club=not args.include_own_club)
        columns = ["player_name", "team_name", "competition", "similarity_score",
                   "player_cosine", "team_cosine", "league_cosine"]
    columns = [c for c in columns if c in results] + (["minutesPlayed"] if "minutesPlayed" in results else [])
    table = results[columns].reset_index(drop=True)
    table.insert(0, "rank", range(1, len(table) + 1))
    print(table.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
