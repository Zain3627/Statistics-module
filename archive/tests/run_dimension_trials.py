"""Reproduce the 8/16/32D AE3 × 8/16D T3/T4 grid (no 32D team models).

Run from statistics-module: .venv/bin/python tests/run_dimension_trials.py
The 16D baseline artifacts are reused without overwriting them. Both experiment
reports are updated immediately after each trained model and each combined test.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from recreate_2025_experiments import ROOT, DATA, DETAIL, OVERVIEW, audit_player, cohort_ids
from statistics_module.auto_encoder.train import run_experiment
from statistics_module.team_embedding.experiments import (
    EXPERIMENTS, GlobalTeamPreprocessor, club_splits, load_frame, score_ae3_test, train_one,
)
from statistics_module.team_embedding.weight_trials import rankings_in_memory, overlap_at_ten

INTRO = (
    "\n\n## Embedding-dimension trials — shared 163-player evaluation cohort\n\n"
    "Seed 42, the original 1,973/247/248 AE3 player split and original club split, "
    "and all original scaling and trait-level formulas remain unchanged. "
    "All player reconstruction losses below use the identical 163 context-eligible held-out players; "
    "team AE reconstruction losses use the original held-out clubs, not player rows. "
    "Each combined CSV contains all 1,776 context-eligible AE3 players across train/validation/test "
    "(1,428/185/163) and separate unit-normalized player, team and league vectors with weights 1/1/1. "
    "The other 692 players remain in each player-only AE3 CSV. "
    "Diagnostic top-ten shares and overlap use only the same 163 test queries and test-only candidates; "
    "they are not similarity accuracy. All league-position profiles and most team-position profiles "
    "are flagged incomplete, so more spread is not proof of better recommendations. "
    "Use `tests/try_auto_encoder_similarity.py CSV --common-test --player-id ID` to inspect any run.\n"
)
OVER_HEADER = (
    "\n| Experiment | AE3 D | Team D | Common player test loss | Team held-out test loss | "
    "Test-only top-10 same league | Same team | Overlap with original same-team-model 16D baseline | CSV | My notes |\n"
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |\n"
)


def upsert_report(doc: Path, key: str, heading: str, result: str, *, overview: bool):
    text = doc.read_text()
    if "## Embedding-dimension trials — shared 163-player evaluation cohort" not in text:
        text += INTRO + (OVER_HEADER if overview else "")
    if overview:
        row = f"| `{key}` | {result} |"
        pattern = rf"^\| `{re.escape(key)}` \|.*$"
        text, count = re.subn(pattern, lambda match: row[:-1] + match[0].split("|")[-2] + "|",
                              text, count=1, flags=re.M)
        if not count:
            text += row + "\n"
    else:
        header = f"### {heading} (`{key}`)"
        metric = f"- **Rerun result:** {result}"
        if header in text:
            section_start = text.index(header)
            next_section = text.find("\n### ", section_start + len(header))
            section = text[section_start:next_section if next_section != -1 else len(text)]
            if "- **Rerun result:**" not in section:
                raise ValueError(f"Result missing from existing section: {key}")
            section = re.sub(r"^- \*\*Rerun result:\*\*[^\n]*", lambda _: metric, section, count=1, flags=re.M)
            text = text[:section_start] + section + text[next_section if next_section != -1 else len(text):]
        else:
            text += f"\n{header}\n\n{metric}\n\n**My notes:**\n\n"
    doc.write_text(text)


def document(key: str, heading: str, detail: str, overview: str):
    upsert_report(DETAIL, key, heading, detail, overview=False)
    upsert_report(OVERVIEW, key, heading, overview, overview=True)


def validate_team(name: str, settings: dict, splits):
    rows = load_frame(DATA / EXPERIMENTS[name][0])
    clubs = rows.loc[rows.entity_type.eq("team")].copy()
    clubs["split"] = [splits[(r.competition, str(r.entity_id))] for r in clubs.itertuples()]
    fitted = GlobalTeamPreprocessor(name == "t4").fit(clubs.loc[clubs.split.eq("train")])
    assert np.allclose(fitted.center, settings["preprocessing"]["center_median"])
    assert np.allclose(fitted.scale, settings["preprocessing"]["iqr_scale"])
    assert settings["trait_levels"] == (name == "t4")
    if name == "t4":
        _, targets, mask = fitted.transform(clubs.loc[clubs.split.eq("test")].head(1))
        n = len(fitted.center)
        assert np.array_equal(mask[:, :n], mask[:, n:])
        assert np.allclose(targets[:, n:], np.tanh(targets[:, :n] * 3), atol=1e-6)


def diagnostics(embedded: pd.DataFrame, baseline: pd.DataFrame):
    test = embedded.loc[embedded.split.eq("test")].copy()
    ranked = rankings_in_memory(test)
    overlap = overlap_at_ten(baseline, ranked)
    spread = {}
    for component in ("player", "team", "league"):
        dims = sorted(c for c in test if c.startswith(f"{component}_embedding_"))
        pairs = []
        for _, group in test.groupby("player_position"):
            vectors = group[dims].to_numpy(dtype=float)
            pairs.extend((vectors @ vectors.T)[np.triu_indices(len(group), 1)])
        spread[component] = (float(np.median(pairs)), float(np.std(pairs)))
    return overlap, spread


def main():
    ids = cohort_ids()
    source = DATA / "player_trait_profiles.csv"
    # Two independently trained AE3 variants. The original 16D run is reused.
    for size in (8, 32):
        label = f"ae3_d{size:02d}"
        run_experiment(source, "ae3", name=label, embedding_size=size, common_test_ids=ids)
        settings = audit_player(label, "ae3", ids)
        assert settings["embedding_size"] == size
        full = settings["test_loss"]
        common = settings["common_player_test"]["loss"]
        blocks = settings["common_player_test"]["loss_by_block"]
        detail = (f"AE3 training-global raw median/IQR and global training-only opportunity-based levels; "
                  f"16D baseline unchanged. Test loss on common 163: **{common:.6f}** "
                  f"(raw {blocks['raw']:.6f}; level {blocks['trait_level']:.6f}); "
                  f"full 248-player test loss **{full:.6f}**. "
                  f"Files `{label}_player_embeddings.csv`, `{label}_settings.json`, `{label}_model.pt`. "
                  f"CSV includes all 2,468 outfield players and marks the common test cohort.")
        document(label, f"AE3 {size}D player model", detail,
                 f"{size} | — | **{common:.6f}** (full 248: {full:.6f}) | — | — | — | — | `{label}_player_embeddings.csv` | ")
        print(label, "common player loss", common, flush=True)

    whole = load_frame(DATA / "team_league_embedding_data.csv")
    splits = club_splits(whole)
    # Two 8D T models; the original 16D T3/T4 are reused, never retrained.
    for name in ("t3", "t4"):
        label = f"{name}_d08"
        settings = train_one(DATA, name, splits, embedding_size=8, run_label=label)
        validate_team(name, settings, splits)
        team_loss = settings["test_loss"]
        detail = (f"Same 2025 team-position rows, pooled training-team-position median/IQR, "
                  f"club split, missingness masks and {'global team-statistic level block' if name == 't4' else 'raw-only objective'} "
                  f"as the original {name.upper()}; **8D** bottleneck. Held-out team test loss **{team_loss:.6f}** "
                  f"(train {settings['reconstruction_loss_by_split']['train']['total']:.6f}; "
                  f"validation {settings['reconstruction_loss_by_split']['validation']['total']:.6f}; "
                  f"best epoch {settings['best_epoch']}). "
                  f"Files `{label}_team_league_embeddings.csv`, `{label}_settings.json`, `{label}_model.pt`.")
        document(label, f"{name.upper()} 8D team model", detail,
                 f"— | 8 | — | **{team_loss:.6f}** | — | — | — | `{label}_team_league_embeddings.csv` | ")
        print(label, "held-out team loss", team_loss, flush=True)

    for name in ("t3", "t4"):
        baseline = pd.read_csv(DATA / f"{name}_ae3_embeddings.csv")
        baseline = baseline.loc[baseline.split.eq("test")].copy()
        assert set(baseline.player_id) == ids
        baseline_ranking = rankings_in_memory(baseline)
        original = json.loads((DATA / f"{name}_settings.json").read_text())["ae3_equal_weight_retrieval"]
        original_player_loss = json.loads((DATA / "ae3_settings.json").read_text())["common_player_test"]["loss"]
        original_team_loss = json.loads((DATA / f"{name}_settings.json").read_text())["test_loss"]
        base_key = f"{name}_ae3"
        document(base_key, f"AE3 16D + {name.upper()} 16D original baseline",
                 f"Existing unmodified AE3 16D + {name.upper()} 16D embedding CSV; player common-163 "
                 f"reconstruction loss **{original_player_loss:.6f}**; "
                 f"team held-out-club test loss **{original_team_loss:.6f}**. "
                 f"Test-only same-league top ten **{100 * original['same_league_top10_share']:.2f}%**, "
                 f"same historical team **{100 * original['same_team_top10_share']:.2f}%**; baseline overlap 100%. "
                 f"File `{base_key}_embeddings.csv` (1,776 context-eligible rows).",
                 f"16 | 16 | **{original_player_loss:.6f}** | **{original_team_loss:.6f}** | "
                 f"{100 * original['same_league_top10_share']:.2f}% | {100 * original['same_team_top10_share']:.2f}% | "
                 f"100.00% | `{base_key}_embeddings.csv` | ")
        # Existing 16D+16D is the baseline, not a new model or overwritten CSV.
        for player_size in (16, 8, 32):
            for team_size in (8, 16):
                if player_size == team_size == 16:
                    continue
                player_label = "ae3" if player_size == 16 else f"ae3_d{player_size:02d}"
                context_label = name if team_size == 16 else f"{name}_d{team_size:02d}"
                key = f"{context_label}_{player_label}"
                result = score_ae3_test(DATA, ROOT, name, player_label=player_label,
                                        context_label=context_label)
                embedded = pd.read_csv(DATA / result["embeddings"])
                assert result["embedding_rows"] == 1776 and result["queries_with_context"] == len(ids)
                assert embedded.split.value_counts().to_dict() == {"train": 1428, "validation": 185, "test": 163}
                assert set(embedded.loc[embedded.split.eq("test"), "player_id"]) == ids
                assert result["player_embedding_size"] == player_size
                assert result["team_league_embedding_size"] == team_size
                assert (embedded[["player_weight", "team_weight", "league_weight"]] == 1).all().all()
                ae = json.loads((DATA / f"{player_label}_settings.json").read_text())
                team = json.loads((DATA / f"{context_label}_settings.json").read_text())
                overlap, spread = diagnostics(embedded, baseline_ranking)
                detail = (f"AE3 **{player_size}D** + {name.upper()} **{team_size}D**; cosine score weights "
                          f"**1/1/1**, within separate unit-normalized embedding spaces. "
                          f"Player common-163 reconstruction loss **{ae['common_player_test']['loss']:.6f}**; "
                          f"team held-out-club loss **{team['test_loss']:.6f}** (different objective). "
                          f"Test-only top-10 same league **{100 * result['same_league_top10_share']:.2f}%**, "
                          f"same historical team **{100 * result['same_team_top10_share']:.2f}%**; "
                          f"overlap with original {name.upper()}+AE3 16D/16D top ten **{100 * overlap:.2f}%**. "
                          f"Same-position test-pair cosine median/std: " + "; ".join(
                              f"{component} {spread[component][0]:.4f}/{spread[component][1]:.4f}"
                              for component in ("player", "team", "league")) +
                          f". CSV `{result['embeddings']}` has 1,776 player/team/league rows, "
                          "including 163 test rows; no recommendation lists or similarity accuracy labels.")
                overview = (f"{player_size} | {team_size} | **{ae['common_player_test']['loss']:.6f}** | "
                            f"**{team['test_loss']:.6f}** | {100 * result['same_league_top10_share']:.2f}% | "
                            f"{100 * result['same_team_top10_share']:.2f}% | {100 * overlap:.2f}% | "
                            f"`{result['embeddings']}` | ")
                document(key, f"AE3 {player_size}D + {name.upper()} {team_size}D", detail, overview)
                print(key, "same league", result["same_league_top10_share"], "baseline overlap", overlap, flush=True)


if __name__ == "__main__":
    main()
