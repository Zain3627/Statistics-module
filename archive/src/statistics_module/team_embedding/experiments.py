"""2025 T1–T4 team AEs and AE3 player/context embedding exports.

Run from statistics-module with ``python -m statistics_module.team_embedding.experiments``.
League rows are inference only. All context-eligible AE3 train, validation and
test players are exported; context comes from historical domestic season data.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from statistics_module.auto_encoder.v3_loss import (
    covariance_penalty, group_balanced_reconstruction, v3_settings, variance_penalty,
)
from statistics_module.team_embedding.features import FEATURES, TEAM_FEATURE_GROUPS, team_group_indices
from statistics_module.team_embedding.pipeline import DOMESTIC
from statistics_module.team_embedding.search import context_similar_players

EXPERIMENTS = {
    "t1": ("team_league_embedding_data.csv", False),
    "t2": ("team_league_embedding_data.csv", True),
    "t3": ("team_league_position_embedding_data.csv", False),
    "t4": ("team_league_position_embedding_data.csv", True),
}
META = ("season_year", "competition", "entity_type", "entity_id", "entity_name",
        "position", "matches_played", "position_complete", "profile_complete")


def club_splits(whole: pd.DataFrame, seed: int = 42) -> dict[tuple[str, str], str]:
    """One deterministic league-stratified split, reused by all four models."""
    clubs = whole.loc[whole.entity_type.eq("team")]
    if clubs.duplicated(["competition", "entity_id"]).any() or clubs.empty:
        raise ValueError("Expected unique nonempty competition/team keys")
    rng = np.random.default_rng(seed)
    mapping = {}
    for competition in sorted(clubs.competition.unique()):
        ids = sorted(clubs.loc[clubs.competition.eq(competition), "entity_id"].astype(str))
        if len(ids) < 10:
            raise ValueError(f"Too few clubs for {competition} train/validation/test split")
        rng.shuffle(ids)
        train_end = int(.8 * len(ids))
        valid_end = int(.9 * len(ids))
        for i, team_id in enumerate(ids):
            mapping[(competition, team_id)] = (
                "train" if i < train_end else "validation" if i < valid_end else "test"
            )
    return mapping


def load_frame(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"entity_id": str})
    if not frame.season_year.eq(2025).all():
        raise ValueError(f"Only 2025 profiles can be used: {path}")
    if not set(FEATURES).issubset(frame):
        raise ValueError(f"Profile missing features: {set(FEATURES) - set(frame)}")
    if frame.duplicated(["competition", "entity_type", "entity_id", "position"]).any():
        raise ValueError(f"Duplicate team/league identity in {path}")
    return frame


class GlobalTeamPreprocessor:
    """One train-only median/IQR per feature, pooled across positions in T3/T4."""

    def __init__(self, levels: bool):
        self.levels = levels
        self.center: np.ndarray | None = None
        self.scale: np.ndarray | None = None
        self.available: np.ndarray | None = None

    def fit(self, training: pd.DataFrame) -> "GlobalTeamPreprocessor":
        if training.empty or not training.entity_type.eq("team").all():
            raise ValueError("Fit preprocessing on training teams only")
        numeric = training[FEATURES].apply(pd.to_numeric, errors="coerce")
        if np.isinf(numeric.to_numpy(dtype=float)).any():
            raise ValueError("Infinite feature value")
        median = numeric.median()
        iqr = numeric.quantile(.75) - numeric.quantile(.25)
        self.available = median.notna().to_numpy()
        self.center = median.fillna(0).to_numpy(dtype=float)
        self.scale = iqr.where(iqr.gt(0), 1).fillna(1).to_numpy(dtype=float)
        return self

    def transform(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.center is None or self.scale is None or self.available is None:
            raise ValueError("Fit preprocessing first")
        raw = frame[FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        if np.isinf(raw).any():
            raise ValueError("Infinite feature value")
        mask = np.isfinite(raw) & self.available
        robust = np.clip((np.where(mask, raw, self.center) - self.center) / self.scale, -3, 3)
        scaled = robust / 3
        targets = np.concatenate((scaled, np.tanh(robust)), axis=1) if self.levels else scaled
        observed = np.concatenate((mask, mask), axis=1) if self.levels else mask
        inputs = np.concatenate((targets, mask.astype(float)), axis=1)
        return (inputs.astype(np.float32), targets.astype(np.float32), observed.astype(np.float32))

    def settings(self) -> dict:
        if self.center is None or self.scale is None or self.available is None:
            raise ValueError("Fit preprocessing first")
        return {
            "feature_columns": FEATURES,
            "center_median": self.center.tolist(), "iqr_scale": self.scale.tolist(),
            "unavailable_training_features": [name for name, available in zip(FEATURES, self.available) if not available],
            "scope": "2025 training-team rows globally pooled (including all positions for T3/T4)",
            "raw_transform": "clip((raw - training_global_median) / training_global_IQR, -3, 3) / 3",
            "missing": "training global median as neutral input; missing targets masked; one availability input per raw feature",
            "trait_transform": (
                "tanh(clip((raw - training_global_median) / training_global_IQR, -3, 3)); "
                "same train-only global cohort; no opportunity shrinkage because team CSVs lack raw opportunities"
                if self.levels else "none"
            ),
        }


class TeamAutoencoder(nn.Module):
    def __init__(self, input_size: int, output_size: int, embedding_size: int = 16):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_size, 64), nn.ReLU(),
                                     nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, embedding_size))
        self.decoder = nn.Sequential(nn.Linear(embedding_size, 32), nn.ReLU(),
                                     nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, output_size))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(inputs))


def block_losses(prediction: torch.Tensor, targets: torch.Tensor, observed: torch.Tensor, levels: bool) -> dict[str, float]:
    blocks = {"raw": (0, len(FEATURES))}
    if levels:
        blocks["trait_level"] = (len(FEATURES), 2 * len(FEATURES))
    result = {}
    for label, (start, end) in blocks.items():
        mask = observed[:, start:end]
        result[label] = float(((prediction[:, start:end] - targets[:, start:end]).square() * mask).sum().item() / max(mask.sum().item(), 1))
    return result


def loss(prediction: torch.Tensor, targets: torch.Tensor, observed: torch.Tensor, levels: bool) -> torch.Tensor:
    count = len(FEATURES)
    raw_mask = observed[:, :count]
    raw = ((prediction[:, :count] - targets[:, :count]).square() * raw_mask).sum() / raw_mask.sum().clamp(min=1)
    if not levels:
        return raw
    level_mask = observed[:, count:]
    level = ((prediction[:, count:] - targets[:, count:]).square() * level_mask).sum() / level_mask.sum().clamp(min=1)
    return (raw + level) / 2


def train_one(root: Path, label: str, splits: dict[tuple[str, str], str], *,
              seed: int = 42, epochs: int = 100, patience: int = 12,
              embedding_size: int = 16, run_label: str | None = None,
              v3: dict | None = None, output_root: Path | None = None) -> dict:
    """Train one team AE. ``v3={"alpha", "beta"}`` uses the AE v3 loss (group-balanced
    reconstruction + VICReg variance/covariance penalties); outputs go to ``output_root``
    (default ``root``) while profiles are read from ``root``."""
    if embedding_size < 1:
        raise ValueError("Embedding size must be positive")
    v3 = v3_settings(v3["alpha"], v3["beta"]) if v3 is not None else None
    output_root = output_root or root
    output_root.mkdir(parents=True, exist_ok=True)
    run_label = run_label or label
    filename, with_levels = EXPERIMENTS[label]
    source = root / filename
    frame = load_frame(source)
    team = frame.loc[frame.entity_type.eq("team")].copy()
    team["split"] = [splits[(row.competition, str(row.entity_id))] for row in team.itertuples()]
    processor = GlobalTeamPreprocessor(with_levels).fit(team.loc[team.split.eq("train")])
    x, y, mask = processor.transform(team)
    if epochs <= 0 or patience <= 0:
        raise ValueError("epochs and patience must be positive")
    torch.manual_seed(seed)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    model = TeamAutoencoder(x.shape[1], y.shape[1], embedding_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    inputs, targets, observed = map(torch.from_numpy, (x, y, mask))
    indices = {part: np.flatnonzero(team.split.eq(part).to_numpy()) for part in ("train", "validation", "test")}
    if not all(len(part) for part in indices.values()):
        raise ValueError("Every split needs at least one team row")
    rng = np.random.default_rng(seed)
    groups = team_group_indices() if v3 is not None else None

    def v3_terms(rows):
        embedding = model.encoder(inputs[rows])
        reconstruction = group_balanced_reconstruction(
            model.decoder(embedding), targets[rows], observed[rows], groups, len(FEATURES))
        variance, covariance = variance_penalty(embedding), covariance_penalty(embedding)
        return reconstruction + v3["alpha"] * variance + v3["beta"] * covariance, reconstruction, variance, covariance

    def objective(rows):
        if v3 is not None:
            return v3_terms(rows)[0]
        return loss(model(inputs[rows]), targets[rows], observed[rows], with_levels)

    best = math.inf
    best_state = None
    best_epoch = 0
    stale = 0
    for epoch in range(1, epochs + 1):
        model.train()
        shuffled = rng.permutation(indices["train"])
        for batch in np.array_split(shuffled, max(1, math.ceil(len(shuffled) / 32))):
            optimizer.zero_grad()
            error = objective(batch)
            error.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            validation = float(objective(indices["validation"]).item())
        if validation < best - 1e-7:
            best, best_epoch, best_state, stale = validation, epoch, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        reconstruction = {
            part: block_losses(
                model(inputs[part_indices]), targets[part_indices], observed[part_indices], with_levels,
            )
            for part, part_indices in indices.items()
        }
        test_blocks = reconstruction["test"]
        test_loss = sum(test_blocks.values()) / len(test_blocks)
        v3_report = None
        if v3 is not None:
            v3_report = {**v3, "loss": "group-balanced reconstruction + alpha*variance + beta*covariance (VICReg terms)",
                         "groups": {name: list(members) for name, members in TEAM_FEATURE_GROUPS.items()},
                         "best_validation_v3_loss": best}
            for part, part_indices in indices.items():
                total, recon, variance, covariance = v3_terms(part_indices)
                blocks = reconstruction[part]
                v3_report[part] = {"v3_loss": float(total), "group_balanced_reconstruction": float(recon),
                                   "variance_penalty": float(variance), "covariance_penalty": float(covariance),
                                   "plain_reconstruction": sum(blocks.values()) / len(blocks)}
        all_x, _, _ = processor.transform(frame)
        vectors = model.encoder(torch.from_numpy(all_x)).numpy()
    norms = np.linalg.norm(vectors, axis=1)
    if not np.isfinite(vectors).all() or (norms <= 1e-8).any():
        raise ValueError(f"Non-finite or zero-length team embeddings: {label}")
    vectors = vectors / norms[:, None]
    exported = frame[list(META)].copy()
    exported["split"] = [splits[(r.competition, str(r.entity_id))] if r.entity_type == "team" else "inference_only" for r in frame.itertuples()]
    for column, values in enumerate(vectors.T):
        exported[f"embedding_{column:02d}"] = values
    embeddings_path = output_root / f"{run_label}_team_league_embeddings.csv"
    exported.to_csv(embeddings_path, index=False)
    settings = {
        "experiment": label, "experiment_id": run_label, "embedding_size": embedding_size,
        "season_year": 2025, "source": filename,
        "team_rows": len(team), "league_inference_rows": int(frame.entity_type.eq("league").sum()),
        "split_counts": team.split.value_counts().to_dict(), "seed": seed,
        "features": len(FEATURES), "trait_levels": with_levels,
        "trait_level_source": "new team feature levels, training-global median/IQR" if with_levels else "none",
        "best_epoch": best_epoch, "epochs_run": epoch,
        "best_validation_loss": best, "test_loss": test_loss, "test_loss_by_block": test_blocks,
        "reconstruction_loss_by_split": {
            part: {"total": sum(blocks.values()) / len(blocks), "by_block": blocks}
            for part, blocks in reconstruction.items()
        },
        "preprocessing": processor.settings(),
        "model": f"{x.shape[1]}-64-32-{embedding_size}-32-64-{y.shape[1]}",
        "limitations": "2025 team and position profiles may be incomplete; league rows include aggregates of held-out clubs and are not independent test targets",
    }
    if v3_report is not None:
        settings["v3"] = v3_report
        settings["best_validation_plain_loss"] = v3_report["validation"]["plain_reconstruction"]
    (output_root / f"{run_label}_settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    torch.save(model.state_dict(), output_root / f"{run_label}_model.pt")
    return settings


def historical_assignments(module_root: Path) -> dict[int, set[tuple[str, str, str]]]:
    """Each player's domestic club with the most minutes (same rule as the v2 cohort).

    Reads only the historical domestic CSVs; never trusts an AE CSV's current team.
    Returns one-element sets so callers can keep treating ambiguity explicitly.
    """
    import tomllib

    from statistics_module.data_preparation.domestic_cohort import main_club_rows

    with (module_root / "config/competitions.toml").open("rb") as stream:
        config = tomllib.load(stream)
    frames = []
    for competition in config["competitions"]:
        if competition["slug"] in DOMESTIC:
            path = module_root / "data" / competition["slug"] / f"{competition['file_prefix']}_25_26_players.csv"
            frames.append(pd.read_csv(path, dtype={"player_id": str, "team_id": str}).assign(competition=competition["slug"]))
    chosen = main_club_rows(pd.concat(frames, ignore_index=True))
    return {
        int(row.player_id): {(row.competition, str(row.team_id), row.team_name)}
        for row in chosen.itertuples(index=False)
    }


def score_ae3_test(root: Path, module_root: Path, label: str, *, limit: int = 10,
                   weights: tuple[float, float, float] = (1, 1, 1),
                   variant: str | None = None, player_label: str = "ae3",
                   context_label: str | None = None) -> dict:
    """Save self-contained vectors/weights; compute summary on demand, not rankings."""
    if limit < 1 or any(not math.isfinite(weight) or weight < 0 for weight in weights) or sum(weights) <= 0:
        raise ValueError("Weights must be finite, nonnegative and not all zero; limit must be positive")
    if variant is not None and (not variant or not all(c.isalnum() or c == "_" for c in variant)):
        raise ValueError("Variant name may contain only letters, digits and underscores")
    context_label = context_label or label
    players = pd.read_csv(root / f"{player_label}_player_embeddings.csv")
    if not players.season_year.eq(2025).all() or players.player_id.duplicated().any():
        raise ValueError("AE3 must contain unique 2025 players")
    player_dims = sorted(col for col in players if col.startswith("embedding_"))
    if not player_dims or player_dims != [f"embedding_{i:02d}" for i in range(len(player_dims))]:
        raise ValueError("Expected contiguous player embedding dimensions")
    player_vectors = players[player_dims].to_numpy(dtype=float)
    if not np.isfinite(player_vectors).all() or not np.allclose(np.linalg.norm(player_vectors, axis=1), 1, atol=1e-3):
        raise ValueError("AE3 player embeddings must be finite unit vectors")
    context = pd.read_csv(root / f"{context_label}_team_league_embeddings.csv", dtype={"entity_id": str})
    position_mode = label in {"t3", "t4"}
    vector_dims = sorted(col for col in context if col.startswith("embedding_"))
    if not vector_dims or vector_dims != [f"embedding_{i:02d}" for i in range(len(vector_dims))]:
        raise ValueError("Expected contiguous team/league embedding dimensions")
    context_vectors = context[vector_dims].to_numpy(dtype=float)
    if not np.isfinite(context_vectors).all() or not np.allclose(np.linalg.norm(context_vectors, axis=1), 1, atol=1e-3):
        raise ValueError("Team/league embeddings must be finite unit vectors")
    team_vectors = {}
    league_vectors = {}
    for row in context.itertuples(index=False):
        key = (row.competition, row.entity_id, row.position)
        vector = np.array([getattr(row, dim) for dim in vector_dims], dtype=float)
        if row.entity_type == "team":
            team_vectors[key] = (vector, bool(row.profile_complete), bool(row.position_complete))
        else:
            league_vectors[(row.competition, row.position)] = (vector, bool(row.profile_complete))
    assignments = historical_assignments(module_root)
    coverage_by_split: dict[str, Counter] = defaultdict(Counter)
    eligible = []
    test_players = players.loc[players.split.eq("test")]
    for row in players.itertuples(index=False):
        coverage = coverage_by_split[str(row.split)]
        domestic = assignments.get(int(row.player_id), set())
        if not domestic:
            coverage["no_domestic_source"] += 1
            continue
        if len(domestic) != 1:
            coverage["ambiguous_domestic_club"] += 1
            continue
        competition, team_id, team_name = next(iter(domestic))
        position = row.player_position if position_mode else "ALL"
        team_context = team_vectors.get((competition, team_id, position))
        league_context = league_vectors.get((competition, position))
        if team_context is None or league_context is None:
            coverage["missing_team_or_league_profile"] += 1
            continue
        coverage["matched"] += 1
        if pd.isna(row.team_id) or str(int(row.team_id)) != team_id:
            coverage["ae3_current_team_mismatch"] += 1
        eligible.append((row, competition, team_id, team_name, team_context, league_context))
    if not eligible:
        raise ValueError("No AE3 players have historical team/league context")
    records = []
    for player, competition, team_id, team_name, team_context, league_context in eligible:
        team_vector, team_complete, position_complete = team_context
        league_vector, league_complete = league_context
        record = {
            "experiment_id": (f"{label}_{variant}" if variant else label)
            if context_label == label and player_label == "ae3"
            else (f"{context_label}_{player_label}_{variant}" if variant else f"{context_label}_{player_label}"),
            "player_id": int(player.player_id), "player_name": player.player_name,
            "player_position": player.player_position, "split": player.split,
            "season_year": 2025, "team_id": team_id, "team_name": team_name,
            "competition": competition, "team_profile_complete": team_complete,
            "team_position_complete": position_complete, "league_profile_complete": league_complete,
            "player_weight": weights[0], "team_weight": weights[1], "league_weight": weights[2],
        }
        for dim, name in enumerate(player_dims):
            record[f"player_embedding_{dim:02d}"] = getattr(player, name)
        for dim, (team_value, league_value) in enumerate(zip(team_vector, league_vector)):
            record[f"team_embedding_{dim:02d}"] = team_value
            record[f"league_embedding_{dim:02d}"] = league_value
        records.append(record)
    output = root / (f"{context_label}_{player_label}_{variant}_embeddings.csv" if variant else f"{context_label}_{player_label}_embeddings.csv")
    embedded = pd.DataFrame.from_records(records)
    embedded.to_csv(output, index=False)
    embedded_test = embedded.loc[embedded.split.eq("test")].copy()
    position_counts = Counter(embedded_test.player_position)
    same_team = same_league = inspected = 0
    for player in embedded_test.itertuples(index=False):
        ranking = context_similar_players(embedded_test, int(player.player_id), limit=limit, exclude_own_club=False)
        inspected += len(ranking)
        same_team += int((ranking.team_id.eq(player.team_id) & ranking.competition.eq(player.competition)).sum())
        same_league += int(ranking.competition.eq(player.competition).sum())
    return {
        "queries_total_ae3_test": len(test_players), "queries_with_context": len(embedded_test),
        "queries_by_position": dict(position_counts), "coverage": dict(coverage_by_split["test"]),
        "coverage_by_split": {part: dict(counts) for part, counts in coverage_by_split.items()},
        "candidates": "interactive search: all context-eligible AE3 players of the same position by default; saved same-league diagnostics: AE3 test-only queries and candidates",
        "scores": "weighted player + team + league cosine; each component uses a unit-normalized embedding from its own model; no vector addition or learned weights",
        "weights": {"player": weights[0], "team": weights[1], "league": weights[2]},
        "player_embedding_size": len(player_dims), "team_league_embedding_size": len(vector_dims),
        "embeddings": str(output.name), "embedding_rows": len(records),
        "same_team_top10_share": same_team / inspected if inspected else None,
        "same_league_top10_share": same_league / inspected if inspected else None,
        "evaluation_limitation": "No ground-truth player-similarity labels. Domestic team/league summaries aggregate players including AE3 test players (transductive context); AE3 player profiles may aggregate continental events or multiple clubs. Do not treat these retrieval statistics as predictive accuracy.",
    }


def run(module_root: Path | None = None, *, seed: int = 42, epochs: int = 100, patience: int = 12) -> dict:
    module_root = module_root or Path(__file__).resolve().parents[3]
    root = module_root / "data/processed/2025"
    whole = load_frame(root / "team_league_embedding_data.csv")
    splits = club_splits(whole, seed)
    results = {}
    for label in EXPERIMENTS:
        settings = train_one(root, label, splits, seed=seed, epochs=epochs, patience=patience)
        retrieval = score_ae3_test(root, module_root, label)
        settings["ae3_equal_weight_retrieval"] = retrieval
        (root / f"{label}_settings.json").write_text(json.dumps(settings, indent=2) + "\n")
        results[label] = {"test_loss": settings["test_loss"], "best_epoch": settings["best_epoch"],
                          "ae3_test_queries_with_context": retrieval["queries_with_context"]}
        print(f"{label}: {results[label]}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="2025 team/league AEs with AE3 test-player retrieval")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=12)
    args = parser.parse_args()
    run(seed=args.seed, epochs=args.epochs, patience=args.patience)


if __name__ == "__main__":
    main()
