"""Train an AE and export full-cohort embeddings plus reproducibility artifacts."""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .features import spec_for, trait_group_indices
from .global_traits import GlobalTraitLevels
from .leagues import DOMESTIC_LEAGUES, DomesticLeagueEncoder
from .model import PlayerAutoencoder, reconstruction_loss
from .position_preprocessing import PositionProfilePreprocessor
from .position_traits import PositionTraitLevels
from .preprocessing import ProfilePreprocessor, assign_splits, prepare_profiles
from .v3_loss import covariance_penalty, group_balanced_reconstruction, v3_settings, variance_penalty


def run_experiment(
    source: Path,
    experiment: str,
    *,
    output_directory: Path | None = None,
    seed: int = 42,
    epochs: int = 100,
    patience: int = 12,
    batch_size: int = 64,
    embedding_size: int = 16,
    learning_rate: float = 1e-3,
    name: str | None = None,
    league_one_hot: bool = False,
    league_weight: float = 0.25,
    common_test_ids: set[int] | None = None,
    v3: dict | None = None,
) -> dict:
    """Run one experiment, never modifying the source profiles.

    `name` can distinguish repeated seeds in the same output directory.
    Test rows never update the model or select the stopping epoch.
    `v3={"alpha": a, "beta": b}` trains with the AE v3 loss (group-balanced
    reconstruction + VICReg variance/covariance penalties, see v3_loss.py);
    early stopping then uses the v3 loss, and the plain v2 reconstruction
    loss is still reported as `test_loss` for comparison.
    """
    v3 = v3_settings(v3["alpha"], v3["beta"]) if v3 is not None else None
    if epochs <= 0 or patience <= 0 or batch_size <= 0 or embedding_size <= 0 or learning_rate <= 0:
        raise ValueError("Training settings must be positive")
    if league_weight < 0:
        raise ValueError("League reconstruction weight must be non-negative")
    if experiment in {"ae0a", "ae0b", "ae3b"} and league_one_hot:
        raise ValueError("AE0a/AE0b/AE3b do not reconstruct league identity")
    spec = spec_for(experiment)
    raw_count = len(spec.traits)
    label = name or f"{experiment}{'_league' if league_one_hot else ''}"
    if not label or not all(c.isalnum() or c in "_-" for c in label):
        raise ValueError("Output name may contain only letters, digits, underscores, or hyphens")
    output_directory = output_directory or source.parent
    output_directory.mkdir(parents=True, exist_ok=True)
    players = prepare_profiles(pd.read_csv(source), experiment)
    if experiment in {"ae0a", "ae0b"} and ("season_year" not in players or not players.season_year.eq(2025).all()):
        raise ValueError("AE0a/AE0b require only 2025 player profiles")
    split = assign_splits(players, seed, spec.positions)
    if common_test_ids is not None:
        test_ids = set(players.loc[split.eq("test"), "player_id"].astype(int))
        if not common_test_ids or not common_test_ids <= test_ids:
            raise ValueError("Common player evaluation IDs must be a nonempty subset of this run's test split")
    global_levels = None
    position_levels = None
    if experiment in {"ae3", "ae3b"}:
        global_levels = (
            GlobalTraitLevels(spec.traits, scope="all goalkeepers; training players only")
            if experiment == "ae3b" else GlobalTraitLevels()
        ).fit(players.loc[split.eq("train")])
        players = players.copy()
        for column, values in global_levels.transform(players).items():
            players[column] = values
    if experiment == "ae0b":
        position_levels = PositionTraitLevels().fit(players.loc[split.eq("train")])
        players = players.copy()
        for column, values in position_levels.transform(players).items():
            players[column] = values
    processor = (
        PositionProfilePreprocessor(experiment) if experiment in {"ae0a", "ae0b"}
        else ProfilePreprocessor(experiment)
    ).fit(players.loc[split.eq("train")])
    prepared = processor.transform(players)
    league_encoder = None
    league_labels = None
    feature_count = len(processor.columns)
    if league_one_hot:
        league_encoder = DomesticLeagueEncoder().fit(players.loc[split.eq("train")])
        league_inputs, league_labels = league_encoder.transform(players)
        # Physical availability indicators follow the numerical features; the
        # one-hot league vector is appended after them, without unknown category.
        prepared.inputs = np.concatenate((prepared.inputs, league_inputs), axis=1)
        prepared.targets = np.concatenate((prepared.targets, league_inputs), axis=1)
        league_observed = np.repeat(
            league_inputs.sum(axis=1, keepdims=True), len(DOMESTIC_LEAGUES), axis=1
        )
        prepared.observed = np.concatenate((prepared.observed, league_observed), axis=1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    model = PlayerAutoencoder(
        feature_count, embedding_size, len(DOMESTIC_LEAGUES) if league_one_hot else 0,
        availability_count=len(spec.masked),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    groups = None
    if v3 is not None:
        groups = trait_group_indices(experiment)
        if feature_count not in {raw_count, 2 * raw_count}:
            raise ValueError("v3 expects one raw block and an optional matching trait-level block")

    def v3_terms(batch_indices) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        embedding = model.encoder(inputs[batch_indices])
        reconstruction = group_balanced_reconstruction(
            model.decoder(embedding), targets[batch_indices], observed[batch_indices], groups, raw_count,
            feature_count=feature_count, league_weight=league_weight,
        )
        variance = variance_penalty(embedding)
        covariance = covariance_penalty(embedding)
        total = reconstruction + v3["alpha"] * variance + v3["beta"] * covariance
        return total, reconstruction, variance, covariance
    inputs = torch.from_numpy(prepared.inputs)
    targets = torch.from_numpy(prepared.targets)
    observed = torch.from_numpy(prepared.observed)
    indices = {key: np.flatnonzero(split.to_numpy() == key) for key in ("train", "validation", "test")}
    rng = np.random.default_rng(seed)
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    stale = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        shuffled = rng.permutation(indices["train"])
        for batch_indices in np.array_split(shuffled, max(1, int(np.ceil(len(shuffled) / batch_size)))):
            optimizer.zero_grad()
            if v3 is not None:
                loss = v3_terms(batch_indices)[0]
            else:
                prediction = model(inputs[batch_indices])
                loss = reconstruction_loss(
                    prediction, targets[batch_indices], observed[batch_indices], raw_count,
                    feature_count=feature_count, league_weight=league_weight,
                )
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            train_loss = _loss_on(model, inputs, targets, observed, indices["train"], feature_count, league_weight, raw_count)
            validation_loss = _loss_on(model, inputs, targets, observed, indices["validation"], feature_count, league_weight, raw_count)
            entry = {"epoch": epoch, "train_loss": train_loss, "validation_loss": validation_loss}
            if v3 is not None:
                # Plain losses stay in train_loss/validation_loss; the v3 objective selects the epoch.
                entry["train_v3_loss"] = float(v3_terms(indices["train"])[0])
                entry["validation_v3_loss"] = float(v3_terms(indices["validation"])[0])
                validation_loss = entry["validation_v3_loss"]
        history.append(entry)
        if validation_loss < best_loss - 1e-7:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_blocks = _block_losses(model, inputs, targets, observed, indices["test"], feature_count, raw_count)
        test_loss = _weighted_loss(test_blocks, league_weight)
        v3_report = None
        if v3 is not None:
            v3_report = {**v3, "loss": "group-balanced reconstruction + alpha*variance + beta*covariance (VICReg terms)",
                         "groups": _group_names(experiment), "best_validation_v3_loss": best_loss}
            for part in ("train", "validation", "test"):
                total, reconstruction, variance, covariance = v3_terms(indices[part])
                v3_report[part] = {
                    "v3_loss": float(total), "group_balanced_reconstruction": float(reconstruction),
                    "variance_penalty": float(variance), "covariance_penalty": float(covariance),
                    "plain_reconstruction": _loss_on(model, inputs, targets, observed, indices[part],
                                                     feature_count, league_weight, raw_count),
                }
        common_blocks = None
        if common_test_ids is not None:
            common_indices = np.flatnonzero(split.eq("test").to_numpy() & players.player_id.isin(common_test_ids).to_numpy())
            common_blocks = _block_losses(model, inputs, targets, observed, common_indices, feature_count, raw_count)
        vectors = model.encoder(inputs).numpy()
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all() or np.any(norms < 1e-8):
        raise ValueError("Encoder produced non-finite or zero-length embeddings")
    vectors = vectors / norms

    metadata = [
        "player_id", "player_name", "team_id", "team_name", "player_position",
        "season_year", "competition", "minutesPlayed",
    ]
    output = players[[column for column in metadata if column in players]].copy()
    output.insert(0, "experiment_id", label)
    output["split"] = split.to_numpy()
    if common_test_ids is not None:
        output["common_test"] = split.eq("test").to_numpy() & players.player_id.isin(common_test_ids).to_numpy()
    if league_labels is not None:
        output["domestic_league"] = league_labels.to_numpy()
    for column, vector in enumerate(vectors.T):
        output[f"embedding_{column:02d}"] = vector
    csv_path = output_directory / f"{label}_player_embeddings.csv"
    settings_path = output_directory / f"{label}_settings.json"
    model_path = output_directory / f"{label}_model.pt"
    metrics = {
        "experiment": experiment, "experiment_id": label, "seed": seed,
        "players": len(players), "split_counts": split.value_counts().to_dict(),
        "feature_count": feature_count, "embedding_size": embedding_size,
        "epochs_run": len(history), "best_epoch": best_epoch,
        "best_validation_loss": best_loss, "test_loss": test_loss,
        "test_loss_by_block": test_blocks,
        "history": history,
        "architecture": f"{prepared.inputs.shape[1]}-64-32-{embedding_size}-32-64-{prepared.targets.shape[1]}",
        "source": str(source), "epochs_limit": epochs, "patience": patience,
        "batch_size": batch_size, "learning_rate": learning_rate,
        "preprocessing": processor.settings(),
        "league_one_hot": league_one_hot,
        "league_reconstruction_weight": league_weight if league_one_hot else 0,
        "trait_level_source": (
            "training-position shrinkage and scaling" if experiment == "ae0b"
            else "none" if experiment == "ae0a"
            else "global training-outfield shrinkage and scaling" if experiment == "ae3"
            else "global training-goalkeeper shrinkage and scaling" if experiment == "ae3b"
            else "precomputed position-relative profile levels" if experiment == "ae2"
            else "none"
        ),
    }
    if v3_report is not None:
        metrics["v3"] = v3_report
        metrics["best_validation_loss"] = best_loss
        metrics["best_validation_plain_loss"] = v3_report["validation"]["plain_reconstruction"]
    if global_levels is not None:
        metrics["global_trait_levels"] = global_levels.settings()
    if position_levels is not None:
        metrics["position_trait_levels"] = position_levels.settings()
    if common_blocks is not None:
        metrics["common_player_test"] = {
            "player_ids": sorted(common_test_ids), "count": len(common_test_ids),
            "loss": _weighted_loss(common_blocks, league_weight), "loss_by_block": common_blocks,
            "scope": "same context-eligible AE3 held-out player IDs across all player and T/W retrieval tests",
        }
    if experiment in {"ae0a", "ae0b"}:
        metrics["test_loss_by_position"] = {
            position: _block_losses(
                model, inputs, targets, observed,
                np.flatnonzero(split.eq("test").to_numpy() & players.player_position.eq(position).to_numpy()),
                feature_count, raw_count,
            )
            for position in ("D", "M", "F")
        }
    if league_encoder is not None:
        metrics["domestic_league_mapping"] = league_encoder.settings()
        metrics["known_domestic_leagues_by_split"] = {
            key: int(league_labels.loc[split.eq(key)].ne("unknown").sum())
            for key in ("train", "validation", "test")
        }
    output.to_csv(csv_path, index=False)
    settings_path.write_text(json.dumps(metrics, indent=2) + "\n")
    torch.save(model.state_dict(), model_path)
    return {"embeddings": str(csv_path), "settings": str(settings_path),
            "checkpoint": str(model_path), "test_loss": test_loss, "best_epoch": best_epoch}


def _group_names(experiment: str) -> dict[str, list[str]]:
    from .features import GK_TRAIT_GROUPS, TRAIT_GROUPS
    groups = GK_TRAIT_GROUPS if experiment == "ae3b" else TRAIT_GROUPS
    return {name: list(members) for name, members in groups.items()}


def _weighted_loss(blocks: dict[str, float], league_weight: float) -> float:
    feature_blocks = [blocks["raw"]] + ([blocks["trait_level"]] if "trait_level" in blocks else [])
    return sum(feature_blocks) / len(feature_blocks) + league_weight * blocks.get("domestic_league", 0)


def _loss_on(model, inputs, targets, observed, indices, feature_count, league_weight, raw_count) -> float:
    return _weighted_loss(_block_losses(model, inputs, targets, observed, indices, feature_count, raw_count), league_weight)


def _block_losses(model, inputs, targets, observed, indices, feature_count, raw_count) -> dict[str, float]:
    # Aggregate per observed cell, not per batch (the last batch may be smaller).
    blocks = {"raw": (0, raw_count)}
    if feature_count > raw_count:
        blocks["trait_level"] = (raw_count, feature_count)
    if targets.shape[1] > feature_count:
        blocks["domestic_league"] = (feature_count, targets.shape[1])
    sums = {name: 0.0 for name in blocks}
    counts = {name: 0.0 for name in blocks}
    for batch in np.array_split(indices, max(1, int(np.ceil(len(indices) / 512)))):
        prediction = model(inputs[batch])
        for name, (start, end) in blocks.items():
            mask = observed[batch, start:end]
            error = (prediction[:, start:end] - targets[batch, start:end]).square()
            sums[name] += (error * mask).sum().item()
            counts[name] += mask.sum().item()
    return {name: sums[name] / max(counts[name], 1) for name in blocks}
