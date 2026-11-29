"""Run every AE v3 trial (same list as the v2 runner) and save one summary.

AE v3 = group-balanced reconstruction + VICReg variance/covariance penalties
(see src/statistics_module/auto_encoder/v3_loss.py). Run from statistics-module:
    .venv/bin/python tests/run_v3_experiments.py

Order:
1. Calibration of alpha (variance) and beta (covariance): AE3 for the player
   models and T4 for the team models. Reference = alpha = beta = 0 (group-balanced
   reconstruction only). Chosen = the strongest pair (largest alpha, then beta)
   whose validation plain reconstruction loss is at most 10% above the reference.
2. Players: AE0a-AE3-league, AE3b, combined AE3+AE3b (v3 loss, chosen pair).
3. Teams/leagues: T1-T4 (v3 loss, chosen team pair) with equal-weight context exports.
4. W0-W5 weight trials (AE3+AE3b v3 with T4 v3).
5. 8D/32D player and 8D team dimension trials.
Outputs: data/processed/2025/v3/ (nothing outside it is written);
summary: data/processed/2025/v3/experiment_summary_v3.json.
Retrieval diagnostics are the v2 ones (test-split queries and candidates of the
same position); they describe rankings, not similarity accuracy.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from run_2025_experiments import PLAYER_RUNS, player_summary  # noqa: E402
from statistics_module.auto_encoder.train import run_experiment  # noqa: E402
from statistics_module.team_embedding.experiments import club_splits, load_frame, score_ae3_test, train_one  # noqa: E402
from statistics_module.team_embedding.search import context_similar_players  # noqa: E402
from statistics_module.team_embedding.weight_trials import WEIGHTS  # noqa: E402

DATA = ROOT / "data/processed/2025"
OUT = DATA / "v3"
SOURCE = DATA / "player_trait_profiles.csv"
SUMMARY = OUT / "experiment_summary_v3.json"
ALPHAS = (0.01, 0.03, 0.1, 0.3)
BETAS = (0.001, 0.01, 0.04)
TOLERANCE = 1.10
TEAM_KEYS = ("team_rows", "league_inference_rows", "split_counts", "model", "best_epoch", "epochs_run",
             "best_validation_loss", "best_validation_plain_loss", "test_loss", "test_loss_by_block",
             "reconstruction_loss_by_split", "v3")


def rankings(embedded: pd.DataFrame) -> dict[int, list[int]]:
    """Test-only top-10 lists. Own club is NOT excluded, exactly as when the documented v2
    diagnostics were produced (context_similar_players excludes it by default only since later)."""
    test = embedded.loc[embedded.split.eq("test")]
    return {int(pid): context_similar_players(test, int(pid), exclude_own_club=False).player_id.astype(int).tolist()
            for pid in test.player_id}


def diagnostics(embedded: pd.DataFrame, baseline: dict[int, list[int]] | None = None) -> dict:
    """Same-league/same-team top-10 shares (and overlap) for outfield, GK and all queries (v2 definitions)."""
    ranked = rankings(embedded)
    lookup = embedded.set_index("player_id")
    result = {}
    for group, positions in (("outfield", {"D", "M", "F"}), ("goalkeeper", {"G"}), ("all", {"G", "D", "M", "F"})):
        queries = [pid for pid in ranked if lookup.loc[pid, "player_position"] in positions]
        inspected = league = team = 0
        overlap = []
        for pid in queries:
            candidates = lookup.loc[ranked[pid]]
            inspected += len(candidates)
            same_league = candidates.competition.eq(lookup.loc[pid, "competition"])
            league += int(same_league.sum())
            team += int((same_league & candidates.team_id.astype(str).eq(str(lookup.loc[pid, "team_id"]))).sum())
            if baseline is not None:
                overlap.append(len(set(ranked[pid]) & set(baseline[pid])) / max(len(ranked[pid]), 1))
        result[group] = {"queries": len(queries),
                         "same_league_top10_share": league / inspected if inspected else None,
                         "same_team_top10_share": team / inspected if inspected else None,
                         "top10_overlap_with_baseline": sum(overlap) / len(overlap) if overlap else None}
    return result


def rescore() -> None:
    """Recompute every retrieval diagnostic from the saved v3 CSVs (no training)."""
    summary = json.loads(SUMMARY.read_text())
    baselines = {}
    for label in ("t1", "t2", "t3", "t4"):
        block = summary["team_models"][label]["equal_weight_retrieval"]
        embedded = pd.read_csv(OUT / block["embeddings"])
        baselines[label] = rankings(embedded)
        block["diagnostics"] = diagnostics(embedded)
    reference = None
    for variant, block in summary["weight_trials"].items():
        embedded = pd.read_csv(OUT / block["embeddings"])
        if reference is None:
            reference = rankings(embedded)
        block["diagnostics"] = diagnostics(embedded, reference)
    for key, block in summary["dimension_trials"].items():
        label = key[:2]
        block["diagnostics"] = diagnostics(pd.read_csv(OUT / block["embeddings"]), baselines[label])
    summary["diagnostics_rule"] = "test-only queries and candidates, same position, own club not excluded (as v2)"
    SUMMARY.write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print("rescored", SUMMARY)


def vector_spread(vectors: np.ndarray) -> dict:
    """Description of how spread out unit vectors are: random-pair cosine and effective rank."""
    cosines = vectors @ vectors.T
    upper = cosines[np.triu_indices(len(vectors), 1)]
    centred = vectors - vectors.mean(axis=0)
    singular = np.linalg.svd(centred, compute_uv=False) ** 2
    share = singular / singular.sum()
    return {"random_pair_cosine": float(upper.mean()), "mean_vector_norm": float(np.linalg.norm(vectors.mean(axis=0))),
            "effective_rank": float(np.exp(-(share * np.log(share + 1e-12)).sum())), "dimensions": vectors.shape[1]}


def player_spread(path: Path) -> dict:
    frame = pd.read_csv(path)
    dims = [c for c in frame if c.startswith("embedding_")]
    return {pos: vector_spread(group[dims].to_numpy(float)) for pos, group in frame.groupby("player_position")}


def team_spread(path: Path) -> dict:
    frame = pd.read_csv(path)
    dims = [c for c in frame if c.startswith("embedding_")]
    teams = frame.loc[frame.entity_type.eq("team")]
    return {"team": vector_spread(teams[dims].to_numpy(float)),
            "league": vector_spread(frame.loc[frame.entity_type.eq("league"), dims].to_numpy(float))}


def pick(rows: list[dict]) -> dict:
    reference = next(row for row in rows if row["alpha"] == 0 and row["beta"] == 0)
    for row in rows:
        row["ratio_to_reference"] = row["validation_plain_loss"] / reference["validation_plain_loss"]
        row["passes_rule"] = row["ratio_to_reference"] <= TOLERANCE
    passing = [row for row in rows if row["passes_rule"] and (row["alpha"], row["beta"]) != (0, 0)]
    chosen = max(passing, key=lambda row: (row["alpha"], row["beta"])) if passing else reference
    for row in rows:
        row["chosen"] = row is chosen
    return {"alpha": chosen["alpha"], "beta": chosen["beta"]}


def calibrate_players() -> tuple[dict, list[dict]]:
    rows = []
    for alpha, beta in [(0.0, 0.0)] + [(a, b) for a in ALPHAS for b in BETAS]:
        name = f"calib_ae3_a{alpha:g}_b{beta:g}".replace(".", "p")
        result = run_experiment(SOURCE, "ae3", output_directory=OUT, name=name, v3={"alpha": alpha, "beta": beta})
        settings = json.loads(Path(result["settings"]).read_text())
        rows.append({"alpha": alpha, "beta": beta, "run": name,
                     "validation_plain_loss": settings["best_validation_plain_loss"],
                     "test_plain_loss": settings["test_loss"], "best_epoch": settings["best_epoch"],
                     "test_variance_penalty": settings["v3"]["test"]["variance_penalty"],
                     "test_covariance_penalty": settings["v3"]["test"]["covariance_penalty"],
                     "spread": player_spread(Path(result["embeddings"]))})
        print("calib player", alpha, beta, round(rows[-1]["validation_plain_loss"], 6), flush=True)
    return pick(rows), rows


def calibrate_teams(splits) -> tuple[dict, list[dict]]:
    rows = []
    for alpha, beta in [(0.0, 0.0)] + [(a, b) for a in ALPHAS for b in BETAS]:
        name = f"calib_t4_a{alpha:g}_b{beta:g}".replace(".", "p")
        settings = train_one(DATA, "t4", splits, run_label=name, v3={"alpha": alpha, "beta": beta}, output_root=OUT)
        rows.append({"alpha": alpha, "beta": beta, "run": name,
                     "validation_plain_loss": settings["best_validation_plain_loss"],
                     "test_plain_loss": settings["test_loss"], "best_epoch": settings["best_epoch"],
                     "test_variance_penalty": settings["v3"]["test"]["variance_penalty"],
                     "test_covariance_penalty": settings["v3"]["test"]["covariance_penalty"],
                     "spread": team_spread(OUT / f"{name}_team_league_embeddings.csv")})
        print("calib team", alpha, beta, round(rows[-1]["validation_plain_loss"], 6), flush=True)
    return pick(rows), rows


def combine_players(names: tuple[str, str], label: str) -> Path:
    frames = [pd.read_csv(OUT / f"{name}_player_embeddings.csv").assign(player_model=name) for name in names]
    combined = pd.concat(frames, ignore_index=True)
    if combined.player_id.duplicated().any():
        raise ValueError("A player appears in both the outfield and goalkeeper models")
    path = OUT / f"{label}_player_embeddings.csv"
    combined.to_csv(path, index=False)
    return path


def context_run(label: str, player_label: str, *, context_label: str | None = None,
                weights=(1, 1, 1), variant: str | None = None, baseline=None) -> tuple[dict, dict]:
    retrieval = score_ae3_test(OUT, ROOT, label, weights=weights, variant=variant,
                               player_label=player_label, context_label=context_label)
    embedded = pd.read_csv(OUT / retrieval["embeddings"])
    if retrieval["coverage"].get("matched", 0) != retrieval["queries_total_ae3_test"]:
        raise ValueError(f"Every player must have team/league context: {retrieval['coverage_by_split']}")
    return {key: retrieval[key] for key in ("embeddings", "embedding_rows", "coverage_by_split", "weights")} | {
        "diagnostics": diagnostics(embedded, baseline)}, rankings(embedded)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary: dict = {"loss": "group-balanced reconstruction + alpha*variance + beta*covariance (VICReg terms)",
                     "calibration": {"grid": {"alpha": ALPHAS, "beta": BETAS}, "tolerance": TOLERANCE,
                                     "rule": "strongest pair (largest alpha, then beta) with validation plain "
                                             "reconstruction <= 1.10 x the alpha=beta=0 reference"},
                     "player_models": {}, "team_models": {}, "weight_trials": {}, "dimension_trials": {}, "spread": {}}
    whole = load_frame(DATA / "team_league_embedding_data.csv")
    splits = club_splits(whole, 42)

    player_v3, summary["calibration"]["player_runs"] = calibrate_players()
    team_v3, summary["calibration"]["team_runs"] = calibrate_teams(splits)
    summary["calibration"]["player_chosen"], summary["calibration"]["team_chosen"] = player_v3, team_v3
    SUMMARY.write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print("chosen", player_v3, team_v3, flush=True)

    for experiment, league in PLAYER_RUNS:
        result = run_experiment(SOURCE, experiment, league_one_hot=league, output_directory=OUT, v3=player_v3)
        label = f"{experiment}{'_league' if league else ''}"
        summary["player_models"][label] = player_summary(result) | {
            "v3": json.loads(Path(result["settings"]).read_text())["v3"]}
        print(label, round(result["test_loss"], 6), flush=True)
    result = run_experiment(SOURCE, "ae3b", output_directory=OUT, v3=player_v3)
    summary["player_models"]["ae3b"] = player_summary(result) | {
        "v3": json.loads(Path(result["settings"]).read_text())["v3"]}
    combine_players(("ae3", "ae3b"), "ae3_ae3b")

    baselines = {}
    for label in ("t1", "t2", "t3", "t4"):
        settings = train_one(DATA, label, splits, v3=team_v3, output_root=OUT)
        retrieval, ranked = context_run(label, "ae3_ae3b")
        baselines[label] = ranked
        summary["team_models"][label] = {key: settings.get(key) for key in TEAM_KEYS} | {
            "equal_weight_retrieval": retrieval}
        print(label, round(settings["test_loss"], 6), flush=True)

    reference = None
    for variant, weights in WEIGHTS.items():
        retrieval, ranked = context_run("t4", "ae3_ae3b", weights=weights, variant=variant, baseline=reference)
        if reference is None:
            reference = ranked
            retrieval["diagnostics"] = diagnostics(pd.read_csv(OUT / retrieval["embeddings"]), reference)
        summary["weight_trials"][variant] = retrieval
        print(variant, retrieval["diagnostics"]["all"], flush=True)

    for size in (8, 32):
        for experiment in ("ae3", "ae3b"):
            name = f"{experiment}_d{size:02d}"
            result = run_experiment(SOURCE, experiment, embedding_size=size, name=name, output_directory=OUT, v3=player_v3)
            summary["player_models"][name] = player_summary(result) | {
                "v3": json.loads(Path(result["settings"]).read_text())["v3"]}
        combine_players((f"ae3_d{size:02d}", f"ae3b_d{size:02d}"), f"ae3_ae3b_d{size:02d}")
    for label in ("t3", "t4"):
        settings = train_one(DATA, label, splits, embedding_size=8, run_label=f"{label}_d08", v3=team_v3, output_root=OUT)
        summary["team_models"][f"{label}_d08"] = {key: settings.get(key) for key in (
            "model", "best_epoch", "best_validation_loss", "best_validation_plain_loss", "test_loss",
            "test_loss_by_block", "v3")}
    for label in ("t3", "t4"):
        for team in (label, f"{label}_d08"):
            for player in ("ae3_ae3b", "ae3_ae3b_d08", "ae3_ae3b_d32"):
                if team == label and player == "ae3_ae3b":
                    continue
                retrieval, _ = context_run(label, player, context_label=team, baseline=baselines[label])
                summary["dimension_trials"][f"{team}_{player}"] = retrieval
                print(team, player, retrieval["diagnostics"]["all"], flush=True)

    summary["diagnostics_rule"] = "test-only queries and candidates, same position, own club not excluded (as v2)"
    summary["spread"] = {
        "v2": {"players": player_spread(DATA / "ae3_ae3b_player_embeddings.csv"),
               "t4": team_spread(DATA / "t4_team_league_embeddings.csv")},
        "v3": {"players": player_spread(OUT / "ae3_ae3b_player_embeddings.csv"),
               "t4": team_spread(OUT / "t4_team_league_embeddings.csv")},
    }
    SUMMARY.write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(f"summary: {SUMMARY}")


if __name__ == "__main__":
    rescore() if "--rescore" in sys.argv else main()
