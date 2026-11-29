"""Exact cosine retrieval over a saved experiment CSV."""

import numpy as np
import pandas as pd

from .features import POSITIONS


def similar_players(
    embeddings: pd.DataFrame,
    player_id: int,
    *,
    limit: int = 10,
    query_split: str | None = None,
    candidate_split: str | None = None,
) -> pd.DataFrame:
    """Rank same-position candidates; the gallery defaults to all splits."""
    if limit < 1:
        raise ValueError("Limit must be positive")
    dimensions = sorted(c for c in embeddings if c.startswith("embedding_"))
    required = {"player_id", "player_position", "split", *dimensions}
    if not dimensions or not required.issubset(embeddings.columns):
        raise ValueError("Missing embedding or metadata columns")
    if embeddings["player_id"].duplicated().any():
        raise ValueError("Duplicate player IDs in embedding CSV")
    queries = embeddings.loc[embeddings["player_id"].eq(player_id)]
    if query_split is not None:
        queries = queries.loc[queries["split"].eq(query_split)]
    if len(queries) != 1:
        raise ValueError(f"Player {player_id} is not available in the requested query split")
    query = queries.iloc[0]
    position = query["player_position"]
    if position not in (*POSITIONS, "G"):
        raise ValueError(f"Unsupported player position: {position!r}")
    candidates = embeddings.loc[
        embeddings["player_position"].eq(position) & embeddings["player_id"].ne(player_id)
    ].copy()
    if candidate_split is not None:
        candidates = candidates.loc[candidates["split"].eq(candidate_split)].copy()
    reference = query[dimensions].to_numpy(dtype=float)
    vectors = candidates[dimensions].to_numpy(dtype=float)
    if not np.isfinite(reference).all() or not np.isfinite(vectors).all():
        raise ValueError("Embeddings must contain finite numbers")
    if not np.isclose(np.linalg.norm(reference), 1, atol=1e-3) or not np.allclose(
        np.linalg.norm(vectors, axis=1), 1, atol=1e-3
    ):
        raise ValueError("Embeddings must be unit-normalized for cosine search")
    candidates["cosine_similarity"] = vectors @ reference
    return candidates.sort_values("cosine_similarity", ascending=False).head(limit).reset_index(drop=True)
