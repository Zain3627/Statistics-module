"""Create self-contained AE3 + T4 embedding CSVs with fixed cosine weights.

Run: python -m statistics_module.team_embedding.weight_trials
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .experiments import score_ae3_test
from .search import context_similar_players


# Predefined comparisons, not optimized against held-out player labels.
WEIGHTS = {
    "w0_player_only": (1.0, 0.0, 0.0),
    "w1_equal": (1 / 3, 1 / 3, 1 / 3),
    "w2_player_priority": (.60, .25, .15),
    "w3_team_priority": (.25, .60, .15),
    "w4_league_priority": (.25, .15, .60),
    "w5_league_light": (.55, .40, .05),
}


def overlap_at_ten(reference: pd.DataFrame, trial: pd.DataFrame) -> float:
    """Mean fraction of each query's ten recommendations shared with baseline."""
    baseline = {int(key): set(part.candidate_id.astype(int)) for key, part in reference.groupby("query_id")}
    comparison = {int(key): set(part.candidate_id.astype(int)) for key, part in trial.groupby("query_id")}
    if not baseline or baseline.keys() != comparison.keys():
        raise ValueError("Weight trials must evaluate exactly the same nonempty query IDs")
    return sum(len(baseline[key] & comparison[key]) / len(baseline[key]) for key in baseline) / len(baseline)


def rankings_in_memory(embeddings: pd.DataFrame) -> pd.DataFrame:
    """Inspect on demand; only embeddings, not ranked lists, are persisted."""
    return pd.DataFrame([
        {"query_id": int(player_id), "candidate_id": int(candidate_id)}
        for player_id in embeddings.player_id
        for candidate_id in context_similar_players(embeddings, int(player_id), exclude_own_club=False).player_id
    ])


def run(module_root: Path | None = None, *, player_label: str = "ae3", context_label: str = "t4") -> dict:
    module_root = module_root or Path(__file__).resolve().parents[3]
    root = module_root / "data/processed/2025"
    if not (root / f"{context_label}_team_league_embeddings.csv").is_file():
        raise FileNotFoundError("First run python -m statistics_module.team_embedding.experiments")
    summary = {}
    baseline = None
    for variant, weights in WEIGHTS.items():
        if abs(sum(weights) - 1) > 1e-9:
            raise ValueError(f"Weights must sum to 1 in {variant}")
        trial = score_ae3_test(root, module_root, "t4", weights=weights, variant=variant,
                               player_label=player_label, context_label=context_label)
        all_embeddings = pd.read_csv(root / trial["embeddings"])
        ranked = rankings_in_memory(all_embeddings.loc[all_embeddings.split.eq("test")].copy())
        if baseline is None:
            baseline = ranked
        trial["mean_top10_overlap_with_player_only"] = overlap_at_ten(baseline, ranked)
        summary[variant] = trial
        print(f"{variant}: same league {trial['same_league_top10_share']:.3f}; player-only overlap {trial['mean_top10_overlap_with_player_only']:.3f}")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Fixed-weight player/team/league trials")
    parser.add_argument("--player-label", default="ae3", help="e.g. ae3_ae3b for outfielders plus goalkeepers")
    run(player_label=parser.parse_args().player_label)
