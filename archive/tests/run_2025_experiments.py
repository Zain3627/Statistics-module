"""Run every 2025 v2 AE trial on the domestic 8-league cohort and save one summary.

Run from statistics-module, after the team profiles and the cohort exist:
    .venv/bin/python -m statistics_module.team_embedding
    .venv/bin/python -m statistics_module.data_preparation.domestic_cohort
    .venv/bin/python tests/run_2025_experiments.py

Order: outfield AE0a-AE3-league, AE3b (goalkeepers), the combined AE3+AE3b
player file, T1-T4 with equal-weight context exports, the W0-W5 weight trials,
then the 8D/32D dimension trials. Every number lands in
data/processed/2025/experiment_summary_v2.json (documentation source).
Retrieval diagnostics use test-split queries and test-split candidates of the
same position; they describe rankings, not similarity accuracy.
"""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from statistics_module.auto_encoder.train import run_experiment  # noqa: E402
from statistics_module.team_embedding.experiments import club_splits, load_frame, score_ae3_test, train_one  # noqa: E402
from statistics_module.team_embedding.search import context_similar_players  # noqa: E402
from statistics_module.team_embedding.weight_trials import WEIGHTS  # noqa: E402

DATA = ROOT / "data/processed/2025"
SOURCE = DATA / "player_trait_profiles.csv"
SUMMARY = DATA / "experiment_summary_v2.json"
PLAYER_RUNS = (
    ("ae0a", False), ("ae0b", False), ("ae1", False), ("ae2", False), ("ae3", False),
    ("ae1", True), ("ae2", True), ("ae3", True),
)


def player_summary(result: dict) -> dict:
    settings = json.loads(Path(result["settings"]).read_text())
    history = settings["history"][settings["best_epoch"] - 1]
    return {key: settings.get(key) for key in (
        "experiment_id", "players", "split_counts", "feature_count", "embedding_size", "architecture",
        "epochs_run", "best_epoch", "best_validation_loss", "test_loss", "test_loss_by_block",
        "test_loss_by_position", "known_domestic_leagues_by_split",
    )} | {"train_loss_at_best_epoch": history["train_loss"]}


def combine_players(names: tuple[str, str], label: str) -> Path:
    """AE3-family outfielders plus AE3b-family goalkeepers in one player CSV."""
    frames = []
    for name, model in zip(names, ("outfield", "goalkeeper")):
        frame = pd.read_csv(DATA / f"{name}_player_embeddings.csv")
        frames.append(frame.assign(player_model=name))
    combined = pd.concat(frames, ignore_index=True)
    if combined.player_id.duplicated().any():
        raise ValueError("A player appears in both the outfield and goalkeeper models")
    path = DATA / f"{label}_player_embeddings.csv"
    combined.to_csv(path, index=False)
    return path


def rankings(embedded: pd.DataFrame) -> dict[int, list[int]]:
    test = embedded.loc[embedded.split.eq("test")]
    return {int(pid): context_similar_players(test, int(pid)).player_id.astype(int).tolist() for pid in test.player_id}


def diagnostics(embedded: pd.DataFrame, baseline: dict[int, list[int]] | None = None) -> dict:
    """Top-10 same-league/same-team shares (and overlap) for outfield and GK queries."""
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
            league += int(candidates.competition.eq(lookup.loc[pid, "competition"]).sum())
            team += int((candidates.competition.eq(lookup.loc[pid, "competition"])
                         & candidates.team_id.astype(str).eq(str(lookup.loc[pid, "team_id"]))).sum())
            if baseline is not None:
                overlap.append(len(set(ranked[pid]) & set(baseline[pid])) / max(len(ranked[pid]), 1))
        result[group] = {
            "queries": len(queries),
            "same_league_top10_share": league / inspected if inspected else None,
            "same_team_top10_share": team / inspected if inspected else None,
            "top10_overlap_with_baseline": sum(overlap) / len(overlap) if overlap else None,
        }
    return result


def context_run(label: str, player_label: str, *, context_label: str | None = None,
                weights=(1, 1, 1), variant: str | None = None, baseline=None) -> tuple[dict, dict]:
    retrieval = score_ae3_test(DATA, ROOT, label, weights=weights, variant=variant,
                               player_label=player_label, context_label=context_label)
    embedded = pd.read_csv(DATA / retrieval["embeddings"])
    if retrieval["coverage"].get("matched", 0) != retrieval["queries_total_ae3_test"]:
        raise ValueError(f"Every v2 player must have team/league context: {retrieval['coverage_by_split']}")
    return {key: retrieval[key] for key in ("embeddings", "embedding_rows", "coverage_by_split", "weights")} | {
        "diagnostics": diagnostics(embedded, baseline)}, rankings(embedded)


def cohort_summary() -> dict:
    profiles = pd.read_csv(SOURCE, usecols=["player_id", "player_position", "competition"])
    combined = pd.read_csv(DATA / "ae3_ae3b_player_embeddings.csv", usecols=["player_id", "split"])
    merged = profiles.merge(combined, on="player_id")
    report = pd.read_csv(DATA / "cohort_report.csv")
    return {
        "players": len(profiles),
        "by_position": profiles.player_position.value_counts().to_dict(),
        "by_league_position": {k: v for k, v in profiles.groupby(["competition", "player_position"]).size().unstack(fill_value=0).to_dict("index").items()},
        "by_split_position": merged.groupby(["split", "player_position"]).size().unstack(fill_value=0).to_dict("index"),
        "by_split_league": merged.groupby(["split", "competition"]).size().unstack(fill_value=0).to_dict("index"),
        "cohort_report_status": report.status.value_counts().to_dict(),
        "kept_players_with_two_domestic_clubs": int(((report.status == "kept") & (report.domestic_rows > 1)).sum()),
    }


def main() -> None:
    summary: dict = {"player_models": {}, "team_models": {}, "weight_trials": {}, "dimension_trials": {}}
    for experiment, league in PLAYER_RUNS:
        result = run_experiment(SOURCE, experiment, league_one_hot=league)
        label = f"{experiment}{'_league' if league else ''}"
        summary["player_models"][label] = player_summary(result)
        print(label, round(result["test_loss"], 6), flush=True)
    summary["player_models"]["ae3b"] = player_summary(run_experiment(SOURCE, "ae3b"))
    combine_players(("ae3", "ae3b"), "ae3_ae3b")
    summary["cohort"] = cohort_summary()

    whole = load_frame(DATA / "team_league_embedding_data.csv")
    splits = club_splits(whole, 42)
    baselines = {}
    for label in ("t1", "t2", "t3", "t4"):
        settings = train_one(DATA, label, splits)
        retrieval, ranked = context_run(label, "ae3_ae3b")
        baselines[label] = ranked
        summary["team_models"][label] = {key: settings[key] for key in (
            "team_rows", "league_inference_rows", "split_counts", "model", "best_epoch", "epochs_run",
            "best_validation_loss", "test_loss", "test_loss_by_block", "reconstruction_loss_by_split",
        )} | {"equal_weight_retrieval": retrieval}
        print(label, round(settings["test_loss"], 6), flush=True)

    reference = None
    for variant, weights in WEIGHTS.items():
        retrieval, ranked = context_run("t4", "ae3_ae3b", weights=weights, variant=variant, baseline=reference)
        if reference is None:
            reference = ranked
            retrieval["diagnostics"] = diagnostics(pd.read_csv(DATA / retrieval["embeddings"]), reference)
        summary["weight_trials"][variant] = retrieval
        print(variant, retrieval["diagnostics"]["all"], flush=True)

    for size in (8, 32):
        for experiment in ("ae3", "ae3b"):
            name = f"{experiment}_d{size:02d}"
            summary["player_models"][name] = player_summary(
                run_experiment(SOURCE, experiment, embedding_size=size, name=name))
        combine_players((f"ae3_d{size:02d}", f"ae3b_d{size:02d}"), f"ae3_ae3b_d{size:02d}")
    for label in ("t3", "t4"):
        settings = train_one(DATA, label, splits, embedding_size=8, run_label=f"{label}_d08")
        summary["team_models"][f"{label}_d08"] = {key: settings[key] for key in (
            "model", "best_epoch", "best_validation_loss", "test_loss", "test_loss_by_block")}
    for label in ("t3", "t4"):
        for team in (label, f"{label}_d08"):
            for player in ("ae3_ae3b", "ae3_ae3b_d08", "ae3_ae3b_d32"):
                if team == label and player == "ae3_ae3b":
                    continue  # the 16D/16D baseline is the equal-weight run above
                retrieval, _ = context_run(label, player, context_label=team, baseline=baselines[label])
                summary["dimension_trials"][f"{team}_{player}"] = retrieval
                print(team, player, retrieval["diagnostics"]["all"], flush=True)
    SUMMARY.write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(f"summary: {SUMMARY}")


if __name__ == "__main__":
    main()
