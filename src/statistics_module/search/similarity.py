"""On-demand player/team/league cosine search over one self-contained table.

Ported from archive/src/statistics_module/team_embedding/search.py.
"""

import numpy as np
import pandas as pd

COMPONENTS = ("player", "team", "league")


def component_dimensions(data: pd.DataFrame) -> dict[str, list[str]]:
    dimensions = {}
    for component in COMPONENTS:
        prefix = f"{component}_embedding_"
        columns = sorted(column for column in data if column.startswith(prefix))
        if not columns or columns != [f"{prefix}{i:02d}" for i in range(len(columns))]:
            raise ValueError(f"{component} embedding columns must be contiguous and nonempty")
        dimensions[component] = columns
    return dimensions


CENTERING_KEYS = {"player": "player_id", "team": "team_id", "league": "competition"}


def center_component_embeddings(data: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Subtract a per-position mean vector from each component, then L2-normalise.

    The raw embeddings all point into a narrow cone, so raw cosines are bunched
    (random pairs score 0.8-0.98). After centring, cosine compares how players
    deviate from the typical player/team/league of their position.

    Means use every row (all splits; a deliberate choice for the production search).
    Each team (team_id) and league (competition) counts once per position, so big
    squads and big leagues do not pull the mean. Returns a copy and the means.
    """
    dimensions = component_dimensions(data)
    required = {"player_position", *CENTERING_KEYS.values()}
    if not required.issubset(data):
        raise ValueError(f"Centring needs columns: {sorted(required - set(data))}")
    output = data.copy()
    settings = {"rule": "v_centred = (v - position mean) / ||v - position mean||",
                "mean_rows": "all splits (train + validation + test)",
                "entity_counted_once": dict(CENTERING_KEYS), "positions": {}}
    for position, group in data.groupby("player_position", sort=True):
        block = settings["positions"][str(position)] = {}
        for component in COMPONENTS:
            dims = dimensions[component]
            entities = group.drop_duplicates(CENTERING_KEYS[component])
            if component != "player":
                # A team/league must have one vector per position; otherwise deduplication would hide data.
                spread = group.groupby(CENTERING_KEYS[component])[dims].std().fillna(0).to_numpy()
                if spread.max(initial=0) > 1e-6:
                    raise ValueError(f"{component} vectors differ within one {CENTERING_KEYS[component]} ({position})")
            mean = entities[dims].to_numpy(dtype=float).mean(axis=0)
            centred = group[dims].to_numpy(dtype=float) - mean
            norms = np.linalg.norm(centred, axis=1, keepdims=True)
            if not np.isfinite(centred).all() or np.any(norms < 1e-8):
                raise ValueError(f"{component} vector equals its position mean ({position}); cannot normalise")
            output.loc[group.index, dims] = centred / norms
            block[component] = {"entities": len(entities), "mean_norm": float(np.linalg.norm(mean)),
                                "mean": [float(value) for value in mean]}
    return output, settings


FOOT_COLUMN = "player_preferred_foot"
FOOT_POSITIONS = frozenset({"D"})


def foot_matches(query_foot, candidate_feet: pd.Series) -> pd.Series:
    """Same preferred foot; "Both" matches either side; unknown candidates never match."""
    known = candidate_feet.isin(["Left", "Right", "Both"])
    if query_foot == "Both":
        return known
    return known & (candidate_feet.eq(query_foot) | candidate_feet.eq("Both"))


def context_similar_players(data: pd.DataFrame, player_id: int, *, limit: int = 10,
                            query_split: str | None = None,
                            candidate_split: str | None = None,
                            exclude_own_club: bool = True,
                            same_foot_for_defenders: bool = False) -> pd.DataFrame:
    """Rank same-position players without storing precomputed recommendations.

    Weights may differ between positions but must be identical within one position;
    the query's position weights are used. Players from the query's own club are
    removed unless ``exclude_own_club`` is False.

    ``same_foot_for_defenders`` (manager-facing search): when the query is a defender,
    keep only candidates with his preferred foot ("Both" matches either side; candidates
    with an unknown foot are removed). If the query's own foot is unknown, no foot filter
    is applied. ``result.attrs["foot_filter"]`` says what happened. Off by default so the
    documented experiment diagnostics stay reproducible.
    """
    if limit < 1:
        raise ValueError("Limit must be positive")
    dimensions = component_dimensions(data)
    columns = {column for group in dimensions.values() for column in group}
    required = {"player_id", "player_name", "player_position", "split", "team_id", "team_name",
                "competition", "player_weight", "team_weight", "league_weight", *columns}
    if not required.issubset(data):
        raise ValueError(f"Context CSV missing columns: {sorted(required - set(data))}")
    if data.player_id.isna().any() or data.player_id.duplicated().any():
        raise ValueError("Context CSV needs unique nonmissing player IDs")
    weight_columns = [f"{name}_weight" for name in COMPONENTS]
    weights = data[weight_columns].to_numpy(dtype=float)
    if not np.isfinite(weights).all() or (weights < 0).any() or (weights.sum(axis=1) <= 0).any():
        raise ValueError("Weights must be finite, nonnegative and not all zero")
    for _, group in data.groupby("player_position")[weight_columns]:
        values = group.to_numpy(dtype=float)
        if not np.allclose(values, values[0], atol=1e-9):
            raise ValueError("Every row of one position must use the same weights")
    for component in COMPONENTS:
        dims = dimensions[component]
        vectors = data[dims].to_numpy(dtype=float)
        if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-3):
            raise ValueError(f"{component} embeddings must be finite unit vectors")
    query = data.loc[data.player_id.eq(player_id)]
    if query_split is not None:
        query = query.loc[query.split.eq(query_split)]
    if len(query) != 1:
        raise ValueError(f"Player {player_id} is not available in the requested query split")
    reference = query.iloc[0]
    candidates = data.loc[data.player_position.eq(reference.player_position) & data.player_id.ne(player_id)].copy()
    if exclude_own_club:
        candidates = candidates.loc[candidates.team_id.astype(str).ne(str(reference.team_id))].copy()
    if candidate_split is not None:
        candidates = candidates.loc[candidates.split.eq(candidate_split)].copy()
    foot_filter = "off"
    if same_foot_for_defenders and reference.player_position in FOOT_POSITIONS:
        if FOOT_COLUMN not in data:
            raise ValueError(f"Same-foot filter needs the {FOOT_COLUMN} column")
        query_foot = reference[FOOT_COLUMN]
        if query_foot in ("Left", "Right", "Both"):
            candidates = candidates.loc[foot_matches(query_foot, candidates[FOOT_COLUMN])].copy()
            foot_filter = f"applied: {query_foot}"
        else:
            foot_filter = "not applied: query player's preferred foot is unknown"
    for component in COMPONENTS:
        dims = dimensions[component]
        candidates[f"{component}_cosine"] = candidates[dims].to_numpy(dtype=float) @ reference[dims].to_numpy(dtype=float)
    query_weights = reference[weight_columns].to_numpy(dtype=float)
    candidates["similarity_score"] = sum(query_weights[i] * candidates[f"{name}_cosine"] for i, name in enumerate(COMPONENTS))
    candidates = candidates.sort_values(["similarity_score", "player_id"], ascending=[False, True])
    result = candidates.head(limit).reset_index(drop=True)
    result.attrs["foot_filter"] = foot_filter
    return result
