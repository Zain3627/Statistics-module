"""Check that the scouting build reproduces the final 2025 v3 embeddings exactly.

Uses data/raw/2025/, the 2025 positions (../web-app/data/teams_players.csv plus
tests/2025_AE_tests/players_position.csv), the 2025 official match counts from
archive/config/competitions.toml, and compares with tests/2025_AE_tests/final_*_v3*.csv.
Expected: identical cohort and cosine 1.000000 for player, team and league vectors.

    .venv/bin/python scripts/verify_scouting_2025.py
"""
import sys, tomllib
import numpy as np, pandas as pd
from statistics_module.scouting.build import build_season

from pathlib import Path
ROOT = str(Path(__file__).resolve().parents[1])
LEAGUES = ["premier_league", "la_liga", "serie_a", "bundesliga", "ligue_1",
           "saudi_pro_league", "turkish_super_lig", "egyptian_premier_league"]
old = tomllib.load(open(f"{ROOT}/archive/config/competitions.toml", "rb"))["settings"]
frames = []
for slug in LEAGUES:
    f = pd.read_csv(f"{ROOT}/data/raw/2025/{slug}.csv").drop(columns=["player_position"], errors="ignore")
    f = f.assign(competition=slug)
    frames.append(f)
rows = pd.concat(frames, ignore_index=True)

def clean(frame):
    v = frame.drop_duplicates("player_id", keep="last").set_index(frame.drop_duplicates("player_id", keep="last").player_id.astype(str)).player_position
    v = v.astype(str).str.strip().str.upper()
    return v.where(v.isin(["G", "D", "M", "F"]))
meta = pd.read_csv(f"{ROOT}/../web-app/data/teams_players.csv")
supp = pd.read_csv(f"{ROOT}/tests/2025_AE_tests/players_position.csv")
positions = clean(meta).combine_first(clean(supp)).dropna().to_dict()

build = build_season(rows, positions, 2025, {s: s for s in LEAGUES}, 450,
                     {"ligue_1": {"Saint-Étienne", "Rodez AF"}},
                     dict(old["team_embedding_matches"]), dict(old["egyptian_match_groups"]["2025"]), centred=False)
print("cohort:", len(build.players), build.cohort_report.status.value_counts().to_dict())

ref = pd.read_csv(f"{ROOT}/tests/2025_AE_tests/final_trial_player_embeddings_v3.csv")
dims = [f"embedding_{i:02d}" for i in range(16)]
mine = build.player_vectors.set_index("player_source_id")
both = ref[ref.player_id.isin(mine.index)]
print(f"reference cohort {len(ref)}, new cohort {len(mine)}, in both {len(both)}")
cos = (both[dims].to_numpy() * mine.loc[both.player_id, [f"e{i:02d}" for i in range(16)]].to_numpy()).sum(axis=1)
print("player cosine (uncentred): min %.6f  p1 %.6f  median %.6f  share>0.9999 %.3f" % (cos.min(), np.quantile(cos, .01), np.median(cos), (cos > 0.9999).mean()))
bad = both.assign(cos=cos).sort_values("cos").head(5)[["player_id", "player_name", "player_position", "cos"]]
print(bad.to_string(index=False))

centred = build_season(rows, positions, 2025, {s: s for s in LEAGUES}, 450,
                       {"ligue_1": {"Saint-Étienne", "Rodez AF"}},
                       dict(old["team_embedding_matches"]), dict(old["egyptian_match_groups"]["2025"]), centred=True)
refc = pd.read_csv(f"{ROOT}/tests/2025_AE_tests/final_similarity_search_v3_centered.csv")
p = centred.player_vectors.set_index("player_source_id")
teams = centred.team_vectors.set_index(["team_source_id", "position"])
leagues = centred.league_vectors.set_index(["competition", "position"])
r = refc[refc.player_id.isin(p.index)]
e = [f"e{i:02d}" for i in range(16)]
def cosines(a, b): return (a * b).sum(axis=1)
pc = cosines(r[[f"player_embedding_{i:02d}" for i in range(16)]].to_numpy(), p.loc[r.player_id, e].to_numpy())
tc = cosines(r[[f"team_embedding_{i:02d}" for i in range(16)]].to_numpy(), teams.loc[list(zip(r.team_id, r.player_position)), e].to_numpy())
lc = cosines(r[[f"league_embedding_{i:02d}" for i in range(16)]].to_numpy(), leagues.loc[list(zip(r.competition, r.player_position)), e].to_numpy())
for name, c in (("player", pc), ("team", tc), ("league", lc)):
    print(f"centred {name:<6} cosine: min {c.min():.6f}  median {np.median(c):.6f}  share>0.9999 {(c > 0.9999).mean():.3f}")
