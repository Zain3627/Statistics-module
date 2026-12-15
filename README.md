# Statistics module

Python pipelines for the "Player Intelligence" part of the graduation project. They
scrape player statistics from SofaScore, load them into Supabase (PostgreSQL), and build
the scouting data behind **trait search** and **player similarity** (player, team and
league embeddings from the frozen 2025 autoencoders).

- Database schema: [`../documentation/DB/football_data_schema.md`](../documentation/DB/football_data_schema.md)
  (diagram code: `football_data_schema.dbml`); created by `db/schema.sql`.
- 2025 autoencoder experiments (how the models were chosen):
  `../documentation/AE trials/`.

## Setup

```sh
cd statistics-module
uv sync                    # Python >= 3.14, CPU-only torch
uv sync --extra app        # also install Streamlit for the demo apps
```

Database commands, pipelines and the Supabase demo need the Supabase connection string in
`statistics-module/.env` (gitignored):

```
DATABASE_URL=postgresql://postgres.<project-ref>:<password>@aws-0-<region>.pooler.supabase.com:5432/postgres
```

Take it from Supabase → Connect → **Session pooler**. Replace `[YOUR-PASSWORD]` including
the brackets; URL-encode `@ : / ? # %` in the password.

Run every command below from `statistics-module/` (`.venv/bin/python ...`, or activate
the venv first).

## Layout

```
config/competitions.toml        what to load (see Configuration)
db/                             reset.sql, schema.sql, migrations/
src/statistics_module/
  config.py                     typed config loader
  sofascore.py                  SofaScore client (curl HTTP/3, pacing, retries)
  db/                           connection, db commands, table writers (football, squads, scouting)
  pipelines/                    historical_stats, current_stats, squads, scouting (+ stats_common helpers)
  scouting/                     cohort, traits, team profiles, frozen-model encoders, centring
    models/                     ae3, ae3b, t4: <name>.pt (weights) + <name>.json (settings, fitted preprocessing)
  search/                       trait search engine, similarity, Supabase loader
apps/                           Streamlit demos (2025 files, Supabase)
scripts/                        one-off checks and migrations
tests/                          unit tests, try_embeddings.py, 2025_AE_tests/ (final 2025 outputs)
data/
  raw/<year>/<competition>.csv  SofaScore player statistics, as returned
  raw/sofascore_seasons/        cached SofaScore season lists
  squads/<season>/<league>.csv  current squads saved by the squads pipeline
  processed/<season>/           scouting pipeline output (table-shaped CSVs)
  cache/                        resumable download checkpoints (gitignored)
archive/                        previous code, config, raw-file folders and tests (reference only)
```

## Configuration (`config/competitions.toml`)

| Section | Used by | Contents |
|---|---|---|
| `[settings]` | all | request delay (3 s), page size, the 112 SofaScore statistics fields |
| `[excluded_clubs."<year>"]` | all | clubs whose rows leaked into another league's export (skipped on load) |
| `[historical]` | historical_stats, current_stats, seed-competitions | `first_year` (2022) and the 15 competitions with slug, name, type, country, SofaScore `tournament_id` |
| `[squads]` | squads | `season`, `cache_max_age_days`, ordered `leagues` (the index shown by the pipeline) |
| `[scouting]` | scouting | `season` (26 = 2026/27), `min_minutes`, the 8 leagues the models were trained on |

Seasons can be written `26` or `2026` (start year of 2026/27).

## Database commands

```sh
.venv/bin/python -m statistics_module.db reset [--yes]           # drop everything in public + all auth users (dry run without --yes)
.venv/bin/python -m statistics_module.db create                  # create the schema (public must be empty)
.venv/bin/python -m statistics_module.db migrate                 # apply db/migrations/*.sql (safe to re-run)
.venv/bin/python -m statistics_module.db seed-competitions       # competitions + SofaScore ids from [historical]
.venv/bin/python -m statistics_module.db remove-excluded-clubs [--yes]   # delete stats rows of [excluded_clubs]
.venv/bin/python -m statistics_module.db clear-squads LEAGUE [--season Y] [--yes]   # delete a league's squads
```

`db/reset.sql` and `db/schema.sql` can also be pasted into the Supabase SQL editor.
Fresh project: `reset --yes` → `create` → `seed-competitions`.

## Pipelines

Run in this order. Every pipeline is safe to re-run and resumes after an interruption.

| # | Command | What it does | Writes |
|---|---|---|---|
| 1 | `python -m statistics_module.pipelines.historical_stats [--years ...] [--competitions ...] [--offline]` | Finished seasons (2022 → last finished; a season starting in Y is finished from July of Y+1). Skips competition-seasons already in Supabase; reuses `data/raw/<year>/<slug>.csv`; downloads only what is missing. | `competition_seasons` (finished), `teams`, `players` (name, slug), `player_competition_season_stats` |
| 2 | `python -m statistics_module.pipelines.current_stats [--competitions ...] [--fresh]` | The season being played: always re-downloads, overwrites its raw files, **replaces** that season's stats (upsert every row, then delete rows missing from the snapshot; their `scouting_players` rows go with them). Skips seasons not started on SofaScore and seasons set `is_active = false`. ~80–110 requests. | same tables (season active) |
| 3 | `python -m statistics_module.pipelines.squads [INDEX] [--refresh]` | Current squads of one league of `[squads]` (asks for the index when omitted). Clubs = clubs with stats for `[squads].season`. One request per club, cached 7 days; uploads once the league is complete. | `players` (birth date, height, foot, nationality, position), `teams` (slug, short name, code, country), `player_team_memberships`; `data/squads/<season>/<league>.csv` |
| 4 | `python -m statistics_module.pipelines.scouting [--no-upload]` | The `[scouting]` season: team/league profiles, cohort (main club, known position, ≥ `min_minutes`), traits, frozen AE3 / AE3b / T4 vectors centred per position. No training. | `data/processed/<season>/*.csv`; replaces the season in `scouting_players` (an extension of the main-club stats row: its key + scouting values only), `player_embeddings`, `team_embeddings`, `league_embeddings` |

In season: `current_stats` → `squads` (each league) → `scouting`. When a season ends, set
its `competition_seasons.is_active` to false; `historical_stats` owns it from then on.

**Checkpoints.** Downloads save every SofaScore page to `data/cache/<pipeline>/<year>/<slug>/`
(historical pages never expire; current-season pages and run state are reused for 12 h);
squads are cached per club; each competition-season (or league, or scouting season) is
uploaded in its own transaction. Re-running the same command continues from there.

## Scripts and demos

### Try any embedding file — `tests/try_embeddings.py`

Pick a player (name or id; asked when omitted) and list the most similar players of his
position (own club excluded unless `--include-own-club`).

```sh
.venv/bin/python tests/try_embeddings.py tests/2025_AE_tests/final_similarity_search_v3_centered.csv --player "Bruno Fernandes"
.venv/bin/python tests/try_embeddings.py tests/2025_AE_tests/final_trial_player_embeddings_v3.csv --player Pedri
.venv/bin/python tests/try_embeddings.py tests/2025_AE_tests/ae3_player_embeddings.csv --player 992587 --limit 20
.venv/bin/python tests/try_embeddings.py data/processed/2026 --player Haaland --weights 0.5,0.3,0.2
```

Accepts a CSV with one vector per player (`embedding_00..` or `e00..`: plain cosine), a CSV
with `player_/team_/league_embedding_..` columns (weighted three-part score), or a scouting
output folder. Weights: `--weights`, else the file's weight columns, else the database's
(0.3823, 0.3873, 0.2304).

### Streamlit demos (`uv sync --extra app`)

```sh
.venv/bin/streamlit run apps/streamlit_2025.py       # final 2025 files in tests/2025_AE_tests/
.venv/bin/streamlit run apps/streamlit_supabase.py   # scouting tables in Supabase (needs DATABASE_URL)
```

Both have a **Trait search** page (position, traits with 1–5 importance, filters, ranked
players with insights) and a **Player similarity** page. The 2025 demo lets you switch
embedding versions and weight sets; the Supabase demo uses the database function
`similar_players` and the season(s) loaded by the scouting pipeline.

### Checks and one-off scripts

```sh
.venv/bin/python scripts/verify_scouting_2025.py        # the scouting code reproduces the final 2025 v3 embeddings (cosine 1.0)
.venv/bin/python scripts/migrate_legacy_raw_files.py    # one-time move of the old raw folders into data/raw/ (already done)
```

Run `verify_scouting_2025.py` after changing anything in `src/statistics_module/scouting/`.

## Trait search rules

Engine: `src/statistics_module/search/` (`TraitSearch`), used by both demos.

- 76 of the 83 catalogue traits are searchable (not: clearance and aerial reliance, big
  chances missed — a hidden-risk warning instead —, dismissals, top speed, caught-save
  share, goals conceded). "Neutral" traits are style traits: the coach picks the high or
  low end.
- Data fixes: players with no shots get xG/90 = 0 and goals − xG = 0; a league where under
  50% of outfield players have physical tracking has distance and sprints unavailable.
- Trait score (0–100): the level within the position (all leagues, or recomputed within his
  own league), or 100 − level for lower-is-better and "low" style choices. A trait with one
  level for the whole position uses the percentile of the raw value instead.
- Score = Σ weight · trait score / Σ weight. A player missing any chosen trait is excluded
  and counted by reason. Percentiles use the whole position before filters; filters
  (league, age, max value, foot — "Both" matches either —, minutes, height, excluded team)
  only remove rows, and personal-information filters also remove players with unknown values.
- Insights: strengths (chosen traits ≥ 75th percentile, unchosen ≥ 90th, finishing above
  xG), weak points (chosen < 50th, weakest trait far below the best, unchosen bottom 10%),
  hidden risks (worse than 85% of the position: losses, errors, cards, duels lost, …),
  warnings (few minutes, mostly a substitute, small samples), and a team-style card
  (possession, direct play, pressing, attack, goal difference, shots faced as percentiles
  within the league) with notes when a trait may be boosted or underrated by the team.

## Similarity

Each scouting player has three 16-D vectors: his own (AE3 for outfielders, AE3b for
goalkeepers), his club's for his position (T4) and his league's for his position (T4). All
are centred on their position's mean and L2-normalised, so cosine compares how a player
deviates from the typical player of his position (0 = unrelated, negative = opposite).
Score = 0.3823 · cos(player) + 0.3873 · cos(team) + 0.2304 · cos(league), same position,
own club excluded — the database function `similar_players(player_id, season, limit)`.
The weights come from the 2025 NSGA-II weight optimisation (single set, 3 goals).

## Tests

```sh
.venv/bin/python -m unittest discover -s tests
```

Database-dependent behaviour was checked against a local Postgres + pgvector
(`docker run pgvector/pgvector:pg17`); the unit tests mock the database.

## Archive

`archive/` keeps the previous implementation for reference: `archive/src/` (2025 trait
profiles, autoencoder training, team embeddings, weight optimisation), `archive/tests/`
(its tests and experiment runners, including the old Streamlit app), `archive/config/` and
`archive/data/` (old raw-file folders). The new code does not import from it.
