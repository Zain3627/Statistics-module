"""Recreate documented 2025 runs, updating both reports after every run.

Run from statistics-module: .venv/bin/python tests/recreate_2025_experiments.py
The common player evaluation cohort is the intersection of the held-out AE3
players with unique historical domestic team/league context. Team AE test
losses retain their separate held-out-club denominator.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from statistics_module.auto_encoder.preprocessing import assign_splits, prepare_profiles
from statistics_module.auto_encoder.position_preprocessing import PositionProfilePreprocessor
from statistics_module.auto_encoder.position_traits import PositionTraitLevels
from statistics_module.auto_encoder.preprocessing import ProfilePreprocessor
from statistics_module.auto_encoder.global_traits import GlobalTraitLevels
from statistics_module.auto_encoder.features import TRAITS
from statistics_module.auto_encoder.train import run_experiment
from statistics_module.feature_pipeline.player_traits import _robust_scale
from statistics_module.feature_pipeline.trait_catalogue import TRAITS_BY_KEY
from statistics_module.team_embedding.experiments import (
    EXPERIMENTS, GlobalTeamPreprocessor, club_splits, historical_assignments,
    load_frame, score_ae3_test, train_one,
)
from statistics_module.team_embedding.weight_trials import WEIGHTS, overlap_at_ten, rankings_in_memory

DATA = ROOT / "data/processed/2025"
DETAIL = DATA / "ae_experiments_details.md"
OVERVIEW = DATA / "ae_experiments_overview.md"
PLAYER_RUNS = (
    ("ae0a", False, "AE0a"), ("ae0b", False, "AE0b"),
    ("ae1", False, "AE1"), ("ae2", False, "AE2"),
    ("ae3", False, "AE3"), ("ae1", True, "AE1-league"),
    ("ae2", True, "AE2-league"), ("ae3", True, "AE3-league"),
)


def replace_once(text, pattern, replacement):
    result, count = re.subn(pattern, replacement, text, count=1, flags=re.M)
    if count != 1:
        raise ValueError(f"Documentation pattern not found: {pattern}")
    return result


def update_docs(label, category, settings, cohort_count):
    """Change only measured fields in the named section/row; leave notes intact."""
    detail = DETAIL.read_text()
    overview = OVERVIEW.read_text()
    if category == "player":
        loss = settings["test_loss"]
        common = settings["common_player_test"]["loss"]
        detail = replace_once(detail, rf"(?s)(### {re.escape(label)} —.*?\n.*?- \*\*Test loss:\*\* )\*\*[^*]+\*\*",
                              lambda m: m[1] + f"**{loss:.6f}**")
        heading = rf"^### {re.escape(label)} —[^\n]*(?:\n\n- \*\*Common \d+-player test loss:\*\*[^\n]*)?"
        detail = replace_once(detail, heading,
                              lambda m: m[0].split("\n\n- **Common")[0] + f"\n\n- **Common {cohort_count}-player test loss:** **{common:.6f}** (same held-out IDs as every player run and T/W retrieval; full test loss below uses 248 players).")
        overview = replace_once(overview, rf"^(\| \*\*{re.escape(label)}\*\*[^\n]*?\| )\*\*\d+\.\d+\*\*(?= (?:<br>|\|))",
                                lambda m: m[1] + f"**{loss:.6f}**")
        overview = replace_once(overview,
                                rf"^(\| \*\*{re.escape(label)}\*\*[^\n]*?\| \*\*{loss:.6f}\*\*)(?: <br> common \*\*[0-9.]+\*\*)? \|",
                                lambda m: m[1] + f" <br> common **{common:.6f}** |")
    elif category == "team":
        loss = settings["test_loss"]
        detail = replace_once(detail, rf"(?s)(### {label.upper()} —.*?\n.*?- \*\*Team AE reconstruction loss \(train / validation / test\):\*\* )\*\*[^*]+\*\*",
                              lambda m: m[1] + "**" + " / ".join(f"{settings['reconstruction_loss_by_split'][part]['total']:.6f}" for part in ("train", "validation", "test")) + "**")
        overview = replace_once(overview, rf"^(\| \*\*{label.upper()} —[^\n]*?\| )\*\*\d+\.\d+\*\*( \|)",
                                lambda m: m[1] + f"**{loss:.6f}**" + m[2])
        overview = replace_once(overview, rf"^\| \*\*{label.upper()}\*\* \|[^\n]*$",
                                lambda m: f"| **{label.upper()}** | " + " | ".join(
                                    f"**{settings['reconstruction_loss_by_split'][part]['total']:.6f}**" +
                                    (" (raw " + f"{settings['reconstruction_loss_by_split'][part]['by_block']['raw']:.6f}" +
                                     "; level " + f"{settings['reconstruction_loss_by_split'][part]['by_block']['trait_level']:.6f}" + ")"
                                     if part in ("train", "test") and "trait_level" in settings['reconstruction_loss_by_split'][part]['by_block'] else "")
                                    for part in ("train", "validation", "test")) + " |" + m[0].split("|")[-2] + "|")
        retrieval = settings["ae3_equal_weight_retrieval"]
        if retrieval["queries_with_context"] != cohort_count:
            raise AssertionError("Team run changed common test cohort")
        detail = replace_once(detail, rf"(?s)(### {label.upper()} —.*?- \*\*Outputs:\*\*[^\n]*?same-league share )\*\*[^*]+\*\*",
                              lambda m: m[1] + f"**{100 * retrieval['same_league_top10_share']:.2f}%**")
    elif category == "weight":
        num = int(label[1:])
        detail = replace_once(detail, rf"(?s)(### W{num} —.*?- \*\*Observed top ten:\*\* )[^\n]*",
                              lambda m: m[1] + f"{100 * settings['same_league_top10_share']:.2f}% same league, {100 * settings['same_team_top10_share']:.2f}% same historical club. {100 * settings['mean_top10_overlap_with_player_only']:.2f}% overlap with W0.")
        overview = replace_once(overview, rf"^(\| \*\*W{num} —[^\n]*?\| [^\n]*? \| )[^|]*\|[^|]*\|[^|]*\|",
                                lambda m: m[1] + f"{100 * settings['same_league_top10_share']:.2f}% | {100 * settings['same_team_top10_share']:.2f}% | {100 * settings['mean_top10_overlap_with_player_only']:.2f}% |")
    DETAIL.write_text(detail)
    OVERVIEW.write_text(overview)


def cohort_ids():
    source = prepare_profiles(pd.read_csv(DATA / "player_trait_profiles.csv"), "ae3")
    split = assign_splits(source, 42)
    assignments = historical_assignments(ROOT)
    frame = load_frame(DATA / "team_league_position_embedding_data.csv")
    keys = {(r.competition, r.entity_id, r.position) for r in frame.loc[frame.entity_type.eq("team")].itertuples()}
    leagues = {(r.competition, r.position) for r in frame.loc[frame.entity_type.eq("league")].itertuples()}
    ids = set()
    for row in source.loc[split.eq("test")].itertuples():
        clubs = assignments.get(int(row.player_id), set())
        if len(clubs) == 1:
            league, team, _ = next(iter(clubs))
            if (league, team, row.player_position) in keys and (league, row.player_position) in leagues:
                ids.add(int(row.player_id))
    if len(ids) != 163:
        raise AssertionError(f"Expected 163 common historical-context test players; found {len(ids)}")
    return ids


def audit_player(label, experiment, ids):
    settings = json.loads((DATA / f"{label}_settings.json").read_text())
    embedding = pd.read_csv(DATA / f"{label}_player_embeddings.csv")
    if set(embedding.loc[embedding.split.eq("test"), "player_id"]) != set(
        pd.read_csv(DATA / "ae3_player_embeddings.csv").query("split == 'test'").player_id
    ) or set(settings["common_player_test"]["player_ids"]) != ids or set(embedding.loc[embedding.common_test, "player_id"]) != ids:
        raise AssertionError(f"Player split/cohort mismatch in {label}")
    preprocessing = settings["preprocessing"]
    source = prepare_profiles(pd.read_csv(DATA / "player_trait_profiles.csv"), experiment)
    training = source.loc[assign_splits(source, 42).eq("train")]
    if experiment in ("ae0a", "ae0b"):
        fitted = PositionProfilePreprocessor(experiment).fit(training)
        for position in ("D", "M", "F"):
            assert np.allclose(fitted.centers[position], preprocessing["raw_medians_by_position"][position])
            assert np.allclose(fitted.scales[position], preprocessing["raw_iqrs_by_position"][position])
    else:
        fitted = ProfilePreprocessor(experiment).fit(training)
        assert np.allclose(fitted.centers, preprocessing["raw_medians_all_outfield"])
        assert np.allclose(fitted.scales, preprocessing["raw_iqrs_all_outfield"])
    expected = {"ae0a": "none", "ae0b": "training-position", "ae1": "none",
                "ae2": "precomputed position-relative", "ae3": "global training-outfield"}[experiment]
    assert settings["trait_level_source"].startswith(expected)
    if experiment == "ae0b":
        refitted = PositionTraitLevels().fit(training).settings()["positions"]
        assert set(refitted) == {"D", "M", "F"}
        for position, traits in refitted.items():
            for trait, params in traits.items():
                saved = settings["position_trait_levels"]["positions"][position][trait]
                assert params["sample_column"] == saved["sample_column"]
                assert np.allclose([params[k] for k in params if k != "sample_column"],
                                   [saved[k] for k in params if k != "sample_column"], equal_nan=True)
    if experiment == "ae3":
        refitted = GlobalTraitLevels().fit(training).settings()["parameters"]
        assert len(refitted) == 70
        for trait, params in refitted.items():
            saved = settings["global_trait_levels"]["parameters"][trait]
            assert params["sample_column"] == saved["sample_column"]
            assert np.allclose([params[k] for k in params if k != "sample_column"],
                               [saved[k] for k in params if k != "sample_column"], equal_nan=True)
    if experiment == "ae2":
        assert "global_trait_levels" not in settings and "position_trait_levels" not in settings
        for trait in TRAITS:
            raw = pd.to_numeric(source[f"raw_{trait}"], errors="coerce")
            opportunities = pd.to_numeric(source[TRAITS_BY_KEY[trait].sample_column], errors="coerce").clip(lower=0)
            median = raw.groupby(source.player_position).transform("median")
            prior = opportunities.where(raw.notna() & opportunities.gt(0)).groupby(source.player_position).transform(lambda group: group.quantile(.25))
            weight = opportunities / (opportunities + prior)
            adjusted = (weight * raw + (1 - weight) * median).where(raw.notna())
            expected = 50 + 50 * np.tanh(adjusted.groupby(source.player_position).transform(_robust_scale))
            assert np.allclose(expected, source[f"trait_level_{trait}"], equal_nan=True, atol=1e-8), trait
    return settings


def main():
    ids = cohort_ids()
    source = DATA / "player_trait_profiles.csv"
    for experiment, league, display in PLAYER_RUNS:
        name = experiment + ("_league" if league else "")
        run_experiment(source, experiment, league_one_hot=league, common_test_ids=ids)
        settings = audit_player(name, experiment, ids)
        update_docs(display, "player", settings, len(ids))
        print(display, "full", settings["test_loss"], "common", settings["common_player_test"]["loss"], flush=True)

    whole = load_frame(DATA / "team_league_embedding_data.csv")
    splits = club_splits(whole)
    baseline_ids = None
    for name in EXPERIMENTS:
        settings = train_one(DATA, name, splits)
        frame = load_frame(DATA / EXPERIMENTS[name][0])
        rows = frame.loc[frame.entity_type.eq("team")].copy()
        rows["split"] = [splits[(r.competition, str(r.entity_id))] for r in rows.itertuples()]
        fitted = GlobalTeamPreprocessor(EXPERIMENTS[name][1]).fit(rows.loc[rows.split.eq("train")])
        assert np.allclose(fitted.center, settings["preprocessing"]["center_median"])
        assert np.allclose(fitted.scale, settings["preprocessing"]["iqr_scale"])
        assert settings["trait_levels"] == EXPERIMENTS[name][1]
        sample = rows.loc[rows.split.eq("test")].head(1)
        _, target, observed = fitted.transform(sample)
        valid = observed[0, :len(fitted.center)].astype(bool)
        raw = sample[settings["preprocessing"]["feature_columns"]].to_numpy(dtype=float)[0]
        robust = np.clip((raw[valid] - fitted.center[valid]) / fitted.scale[valid], -3, 3)
        assert np.allclose(target[0, :len(fitted.center)][valid], robust / 3)
        if EXPERIMENTS[name][1]:
            assert np.allclose(target[0, len(fitted.center):][valid], np.tanh(robust))
        retrieval = score_ae3_test(DATA, ROOT, name)
        exported = pd.read_csv(DATA / retrieval["embeddings"])
        matched_ids = set(exported.loc[exported.split.eq("test"), "player_id"])
        assert matched_ids == ids and (baseline_ids is None or set(exported.player_id) == baseline_ids)
        baseline_ids = set(exported.player_id)
        assert set(exported.split) == {"train", "validation", "test"}
        assert (exported[["player_weight", "team_weight", "league_weight"]] == 1).all().all()
        settings["ae3_equal_weight_retrieval"] = retrieval
        (DATA / f"{name}_settings.json").write_text(json.dumps(settings, indent=2) + "\n")
        update_docs(name, "team", settings, len(ids))
        print(name, settings["test_loss"], retrieval["same_league_top10_share"], flush=True)

    baseline = None
    for variant, weights in WEIGHTS.items():
        trial = score_ae3_test(DATA, ROOT, "t4", weights=weights, variant=variant)
        embedded = pd.read_csv(DATA / trial["embeddings"])
        assert set(embedded.player_id) == baseline_ids
        assert set(embedded.loc[embedded.split.eq("test"), "player_id"]) == ids
        assert np.allclose(embedded[["player_weight", "team_weight", "league_weight"]].to_numpy(), weights)
        ranked = rankings_in_memory(embedded.loc[embedded.split.eq("test")].copy())
        if baseline is None:
            baseline = ranked
        trial["mean_top10_overlap_with_player_only"] = overlap_at_ten(baseline, ranked)
        update_docs(variant.split("_")[0], "weight", trial, len(ids))
        print(variant, trial["same_league_top10_share"], flush=True)


if __name__ == "__main__":
    main()
