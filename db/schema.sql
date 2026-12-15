-- Football Intelligence Platform: create the agreed schema (empty tables).
--
-- Source of truth: documentation/DB/football_data_schema.{md,dbml}
-- Run on an empty project (after db/reset.sql) with:
--   .venv/bin/python -m statistics_module.db create
-- or paste into the Supabase dashboard SQL editor.
--
-- Conventions
--   * Our own ids (identity); SofaScore ids live in source_id.
--   * Single-column foreign keys, except scouting_players, which extends a
--     statistics row through its full key. Foreign-key columns that do not lead a
--     primary key get an index (Postgres does not create them automatically).
--   * Row Level Security is on for every table: anyone with the API key may
--     read, nobody may write through the API. The loaders connect as the
--     postgres role, which bypasses RLS.
--   * NULL = not measured, 0 = measured and zero.

begin;

create extension if not exists vector with schema extensions;

-- ===========================================================================
-- Competitions and their seasons
-- ===========================================================================

create table public.competitions (
  id bigint generated always as identity primary key,
  slug text not null unique,
  name text not null,
  competition_type text not null
    check (competition_type in ('domestic_league', 'domestic_cup', 'continental_club')),
  country text,
  source_id bigint not null unique,
  logo_path text
);
comment on table public.competitions is 'One row per competition, independent of time.';
comment on column public.competitions.slug is 'Our key, e.g. premier_league (TOML slug).';
comment on column public.competitions.source_id is 'SofaScore unique-tournament id.';

create table public.competition_seasons (
  id bigint generated always as identity primary key,
  competition_id bigint not null references public.competitions (id),
  source_id bigint not null unique,
  start_year smallint not null,
  label text not null,
  is_active boolean not null default true,
  unique (competition_id, start_year)
);
comment on table public.competition_seasons is 'One edition of a competition, e.g. Premier League 2026/27.';
comment on column public.competition_seasons.start_year is '2026 means the 2026/27 season.';
comment on column public.competition_seasons.label is 'SofaScore label, e.g. 26/27 or 2026.';
comment on column public.competition_seasons.is_active is 'true = still being played and re-fetched; set false by hand when it ends.';

-- ===========================================================================
-- Teams and players
-- ===========================================================================

create table public.teams (
  id bigint generated always as identity primary key,
  source_id bigint not null unique,
  name text not null,
  slug text,
  short_name text,
  name_code text,
  country text,
  logo_path text
);
comment on table public.teams is 'Every team seen in any loaded stats file; metadata is NULL when SofaScore squad data was never collected.';

create table public.players (
  id bigint generated always as identity primary key,
  source_id bigint not null unique,
  name text not null,
  slug text not null,
  short_name text,
  first_name text,
  last_name text,
  date_of_birth date,
  height_cm smallint,
  preferred_foot text check (preferred_foot in ('Left', 'Right', 'Both')),
  country text,
  position char(1) check (position in ('G', 'D', 'M', 'F'))
);
comment on table public.players is 'One row per person. No team and no year: those come from the stats rows.';
comment on column public.players.country is 'Nationality.';
comment on column public.players.position is 'Latest known position (SofaScore or manual research).';

create table public.player_team_memberships (
  player_id bigint primary key references public.players (id),
  team_id bigint not null references public.teams (id),
  jersey_number smallint,
  market_value numeric(14, 2),
  contract_until date,
  captured_at timestamptz not null
);
create index player_team_memberships_team_id_idx on public.player_team_memberships (team_id);
comment on table public.player_team_memberships is 'Current squad only: one row per player, overwritten on every squad scrape.';
comment on column public.player_team_memberships.market_value is 'SofaScore proposedMarketValue.';

-- ===========================================================================
-- Season statistics
-- ===========================================================================

create table public.player_competition_season_stats (
  player_id bigint not null references public.players (id),
  team_id bigint not null references public.teams (id),
  competition_season_id bigint not null references public.competition_seasons (id),

  -- Overview
  rating numeric(4, 2),
  total_rating numeric,
  count_rating integer,
  minutes_played integer,
  matches_started integer,
  appearances integer,
  totw_appearances integer,
  -- Attacking and shooting
  goals integer,
  big_chances_created integer,
  big_chances_missed integer,
  assists integer,
  expected_assists numeric,
  goals_assists_sum integer,
  total_shots integer,
  shots_on_target integer,
  shots_off_target integer,
  goal_conversion_percentage numeric,
  penalties_taken integer,
  penalty_goals integer,
  penalty_won integer,
  penalty_conceded integer,
  shot_from_set_piece integer,
  free_kick_goal integer,
  goals_from_inside_the_box integer,
  goals_from_outside_the_box integer,
  shots_from_inside_the_box integer,
  shots_from_outside_the_box integer,
  headed_goals integer,
  left_foot_goals integer,
  right_foot_goals integer,
  hit_woodwork integer,
  own_goals integer,
  offsides integer,
  blocked_shots integer,
  pass_to_assist integer,
  penalty_conversion numeric,
  set_piece_conversion numeric,
  attempt_penalty_miss integer,
  attempt_penalty_post integer,
  attempt_penalty_target integer,
  scoring_frequency numeric,
  expected_goals numeric,
  -- Passing and chance creation
  accurate_passes integer,
  inaccurate_passes integer,
  total_passes integer,
  accurate_passes_percentage numeric,
  accurate_own_half_passes integer,
  accurate_opposition_half_passes integer,
  accurate_final_third_passes integer,
  key_passes integer,
  accurate_crosses integer,
  accurate_crosses_percentage numeric,
  accurate_long_balls integer,
  accurate_long_balls_percentage numeric,
  total_chipped_passes integer,
  accurate_chipped_passes integer,
  total_attempt_assist integer,
  total_cross integer,
  total_long_balls integer,
  total_own_half_passes integer,
  total_opposition_half_passes integer,
  -- Dribbling, possession and duels
  successful_dribbles integer,
  successful_dribbles_percentage numeric,
  ground_duels_won integer,
  ground_duels_won_percentage numeric,
  aerial_duels_won integer,
  aerial_duels_won_percentage numeric,
  total_duels_won integer,
  total_duels_won_percentage numeric,
  dispossessed integer,
  possession_lost integer,
  possession_won_att_third integer,
  touches integer,
  was_fouled integer,
  fouls integer,
  dribbled_past integer,
  total_contest integer,
  duel_lost integer,
  aerial_lost integer,
  -- Defending and discipline
  tackles integer,
  interceptions integer,
  yellow_cards integer,
  direct_red_cards integer,
  red_cards integer,
  clearances integer,
  error_lead_to_goal integer,
  error_lead_to_shot integer,
  tackles_won integer,
  tackles_won_percentage numeric,
  yellow_red_cards integer,
  ball_recovery integer,
  outfielder_blocks integer,
  -- Goalkeeping
  saves integer,
  clean_sheet integer,
  penalty_faced integer,
  penalty_save integer,
  saved_shots_from_inside_the_box integer,
  saved_shots_from_outside_the_box integer,
  goals_conceded_inside_the_box integer,
  goals_conceded_outside_the_box integer,
  punches integer,
  runs_out integer,
  successful_runs_out integer,
  high_claims integer,
  crosses_not_claimed integer,
  goals_conceded integer,
  saves_caught integer,
  saves_parried integer,
  goal_kicks integer,
  -- Physical
  kilometers_covered numeric,
  number_of_sprints integer,
  top_speed numeric,
  captured_at timestamptz not null,
  primary key (player_id, team_id, competition_season_id)
);
create index player_competition_season_stats_team_id_idx
  on public.player_competition_season_stats (team_id);
create index player_competition_season_stats_competition_season_id_idx
  on public.player_competition_season_stats (competition_season_id);
comment on table public.player_competition_season_stats is 'One row per player, team and competition-season; the 112 SofaScore metrics as returned.';

-- ===========================================================================
-- Scouting layer (pipeline output; a season is replaced as a whole on re-run)
-- ===========================================================================

create table public.scouting_players (
  -- Key of the statistics row this row extends (minutes and all statistics live there)
  player_id bigint not null,
  team_id bigint not null,
  competition_season_id bigint not null,
  position char(1) not null check (position in ('G', 'D', 'M', 'F')),

  -- Team context (trait-search insights)
  team_matches_played numeric,
  team_style_possession real,
  team_style_direct real,
  team_style_pressing real,
  team_style_attack real,
  team_style_goal_difference real,
  team_style_shots_faced real,
  -- Attempt counts behind ratio traits that sum two statistics (low-sample warnings);
  -- counts that are a single statistic are read from the statistics row
  sample_aerial_duels double precision,
  sample_caught_or_parried double precision,
  sample_claim_events double precision,
  sample_claim_or_punch double precision,
  sample_ground_duels double precision,
  sample_inside_box_shots_faced double precision,
  sample_outside_box_shots_faced double precision,
  sample_shots_faced double precision,
  sample_total_duels double precision,
  -- Raw trait values (per 90 or ratio); NULL = not measured
  raw_passes_per90 double precision,
  raw_touches_per90 double precision,
  raw_passes_per_touch double precision,
  raw_own_half_pass_share double precision,
  raw_opposition_half_pass_share double precision,
  raw_opposition_half_passes_per90 double precision,
  raw_final_third_passes_per90 double precision,
  raw_final_third_pass_share double precision,
  raw_pass_accuracy double precision,
  raw_possession_losses_per90 double precision,
  raw_possession_losses_per100_touches double precision,
  raw_dispossessed_per90 double precision,
  raw_long_balls_per90 double precision,
  raw_long_ball_share double precision,
  raw_long_ball_accuracy double precision,
  raw_chipped_passes_per90 double precision,
  raw_chipped_pass_share double precision,
  raw_chipped_pass_accuracy double precision,
  raw_crosses_per90 double precision,
  raw_crossing_share double precision,
  raw_cross_accuracy double precision,
  raw_key_passes_per90 double precision,
  raw_big_chances_created_per90 double precision,
  raw_expected_assists_per90 double precision,
  raw_assists_per90 double precision,
  raw_dribble_attempts_per90 double precision,
  raw_successful_dribbles_per90 double precision,
  raw_dribble_success double precision,
  raw_dribble_reliance double precision,
  raw_fouls_won_per90 double precision,
  raw_shots_per90 double precision,
  raw_shots_on_target_per90 double precision,
  raw_shot_accuracy double precision,
  raw_expected_goals_per90 double precision,
  raw_expected_goals_per_shot double precision,
  raw_goals_per90 double precision,
  raw_non_penalty_goals_per90 double precision,
  raw_goals_minus_xg_per90 double precision,
  raw_goal_conversion double precision,
  raw_inside_box_shots_per90 double precision,
  raw_outside_box_shots_per90 double precision,
  raw_box_shot_share double precision,
  raw_big_chances_missed_per90 double precision,
  raw_headed_goals_per90 double precision,
  raw_penalties_won_per90 double precision,
  raw_offsides_per90 double precision,
  raw_attacking_third_recoveries_per90 double precision,
  raw_tackles_per90 double precision,
  raw_tackle_success double precision,
  raw_interceptions_per90 double precision,
  raw_ball_recoveries_per90 double precision,
  raw_clearances_per90 double precision,
  raw_clearance_reliance double precision,
  raw_defensive_blocks_per90 double precision,
  raw_defensive_activity_per90 double precision,
  raw_dribbled_past_per90 double precision,
  raw_defensive_errors_per90 double precision,
  raw_duels_per90 double precision,
  raw_duel_win_rate double precision,
  raw_ground_duels_per90 double precision,
  raw_ground_duel_win_rate double precision,
  raw_aerial_duels_per90 double precision,
  raw_aerial_duel_win_rate double precision,
  raw_aerial_reliance double precision,
  raw_fouls_per90 double precision,
  raw_yellow_cards_per90 double precision,
  raw_dismissals_per90 double precision,
  raw_distance_covered_per90 double precision,
  raw_sprints_per90 double precision,
  raw_top_speed double precision,
  raw_saves_per90 double precision,
  raw_save_percentage double precision,
  raw_inside_box_save_rate double precision,
  raw_outside_box_save_rate double precision,
  raw_goals_conceded_per90 double precision,
  raw_high_claims_per90 double precision,
  raw_crosses_not_claimed_per90 double precision,
  raw_claim_success_proxy double precision,
  raw_punch_share double precision,
  raw_caught_save_share double precision,
  raw_sweeper_actions_per90 double precision,
  raw_sweeper_success double precision,
  raw_penalty_save_rate double precision,
  -- Pooled trait levels 0-100 within position (50 + 50*tanh of robust-scaled value)
  trait_level_passes_per90 real,
  trait_level_touches_per90 real,
  trait_level_passes_per_touch real,
  trait_level_own_half_pass_share real,
  trait_level_opposition_half_pass_share real,
  trait_level_opposition_half_passes_per90 real,
  trait_level_final_third_passes_per90 real,
  trait_level_final_third_pass_share real,
  trait_level_pass_accuracy real,
  trait_level_possession_losses_per90 real,
  trait_level_possession_losses_per100_touches real,
  trait_level_dispossessed_per90 real,
  trait_level_long_balls_per90 real,
  trait_level_long_ball_share real,
  trait_level_long_ball_accuracy real,
  trait_level_chipped_passes_per90 real,
  trait_level_chipped_pass_share real,
  trait_level_chipped_pass_accuracy real,
  trait_level_crosses_per90 real,
  trait_level_crossing_share real,
  trait_level_cross_accuracy real,
  trait_level_key_passes_per90 real,
  trait_level_big_chances_created_per90 real,
  trait_level_expected_assists_per90 real,
  trait_level_assists_per90 real,
  trait_level_dribble_attempts_per90 real,
  trait_level_successful_dribbles_per90 real,
  trait_level_dribble_success real,
  trait_level_dribble_reliance real,
  trait_level_fouls_won_per90 real,
  trait_level_shots_per90 real,
  trait_level_shots_on_target_per90 real,
  trait_level_shot_accuracy real,
  trait_level_expected_goals_per90 real,
  trait_level_expected_goals_per_shot real,
  trait_level_goals_per90 real,
  trait_level_non_penalty_goals_per90 real,
  trait_level_goals_minus_xg_per90 real,
  trait_level_goal_conversion real,
  trait_level_inside_box_shots_per90 real,
  trait_level_outside_box_shots_per90 real,
  trait_level_box_shot_share real,
  trait_level_big_chances_missed_per90 real,
  trait_level_headed_goals_per90 real,
  trait_level_penalties_won_per90 real,
  trait_level_offsides_per90 real,
  trait_level_attacking_third_recoveries_per90 real,
  trait_level_tackles_per90 real,
  trait_level_tackle_success real,
  trait_level_interceptions_per90 real,
  trait_level_ball_recoveries_per90 real,
  trait_level_clearances_per90 real,
  trait_level_clearance_reliance real,
  trait_level_defensive_blocks_per90 real,
  trait_level_defensive_activity_per90 real,
  trait_level_dribbled_past_per90 real,
  trait_level_defensive_errors_per90 real,
  trait_level_duels_per90 real,
  trait_level_duel_win_rate real,
  trait_level_ground_duels_per90 real,
  trait_level_ground_duel_win_rate real,
  trait_level_aerial_duels_per90 real,
  trait_level_aerial_duel_win_rate real,
  trait_level_aerial_reliance real,
  trait_level_fouls_per90 real,
  trait_level_yellow_cards_per90 real,
  trait_level_dismissals_per90 real,
  trait_level_distance_covered_per90 real,
  trait_level_sprints_per90 real,
  trait_level_top_speed real,
  trait_level_saves_per90 real,
  trait_level_save_percentage real,
  trait_level_inside_box_save_rate real,
  trait_level_outside_box_save_rate real,
  trait_level_goals_conceded_per90 real,
  trait_level_high_claims_per90 real,
  trait_level_crosses_not_claimed_per90 real,
  trait_level_claim_success_proxy real,
  trait_level_punch_share real,
  trait_level_caught_save_share real,
  trait_level_sweeper_actions_per90 real,
  trait_level_sweeper_success real,
  trait_level_penalty_save_rate real,
  primary key (player_id, team_id, competition_season_id),
  constraint scouting_players_stats_fkey foreign key (player_id, team_id, competition_season_id)
    references public.player_competition_season_stats (player_id, team_id, competition_season_id)
    on delete cascade
);
create index scouting_players_team_id_idx on public.scouting_players (team_id);
create index scouting_players_competition_season_id_idx on public.scouting_players (competition_season_id);
comment on table public.scouting_players is 'Extension of player_competition_season_stats for chosen players (domestic club with a team profile, known position, at least min_minutes): one row per chosen statistics row, at most one per player and season. Holds only the scouting values; the statistics come from the referenced row.';

create table public.player_embeddings (
  player_id bigint not null references public.players (id),
  start_year smallint not null,
  embedding extensions.vector(16) not null,
  primary key (player_id, start_year)
);
comment on table public.player_embeddings is 'AE3 (outfield) / AE3b (goalkeepers) vectors, centred per position and L2-normalised.';

create table public.team_embeddings (
  team_id bigint not null references public.teams (id),
  competition_season_id bigint not null references public.competition_seasons (id),
  position char(1) not null check (position in ('G', 'D', 'M', 'F')),
  embedding extensions.vector(16) not null,
  primary key (team_id, competition_season_id, position)
);
create index team_embeddings_competition_season_id_idx on public.team_embeddings (competition_season_id);
comment on table public.team_embeddings is 'T4 team vectors per position, centred per position and L2-normalised.';

create table public.league_embeddings (
  competition_season_id bigint not null references public.competition_seasons (id),
  position char(1) not null check (position in ('G', 'D', 'M', 'F')),
  embedding extensions.vector(16) not null,
  primary key (competition_season_id, position)
);
comment on table public.league_embeddings is 'T4 league vectors per position, centred per position and L2-normalised.';

-- ===========================================================================
-- View: which competitions each team played in each season
-- ===========================================================================

create view public.team_competitions
with (security_invoker = true) as
select distinct
       s.team_id,
       t.name             as team_name,
       cs.id              as competition_season_id,
       cs.start_year,
       cs.label,
       cs.is_active,
       c.id               as competition_id,
       c.slug,
       c.name             as competition_name,
       c.competition_type,
       c.country
from public.player_competition_season_stats s
join public.teams t                on t.id  = s.team_id
join public.competition_seasons cs on cs.id = s.competition_season_id
join public.competitions c         on c.id  = cs.competition_id;

-- ===========================================================================
-- Function: similarity search (fixed 2025 v3 single-scope weights)
-- ===========================================================================

create function public.similar_players(p_player bigint, p_year smallint, p_limit int default 10)
returns table (player_id bigint, score double precision,
               cos_player double precision, cos_team double precision, cos_league double precision)
language sql
stable
security invoker
set search_path = public, extensions
as $$
  with season as (
    select sp.player_id, sp.team_id, sp.competition_season_id, sp.position
      from scouting_players sp
      join competition_seasons cs on cs.id = sp.competition_season_id
     where cs.start_year = p_year
  ), q as (
    select sp.position, sp.team_id,
           pe.embedding as pv, te.embedding as tv, le.embedding as lv
    from season sp
    join player_embeddings pe on (pe.player_id, pe.start_year) = (sp.player_id, p_year)
    join team_embeddings te   on (te.team_id, te.competition_season_id, te.position)
                               = (sp.team_id, sp.competition_season_id, sp.position)
    join league_embeddings le on (le.competition_season_id, le.position)
                               = (sp.competition_season_id, sp.position)
    where sp.player_id = p_player
  )
  select c.player_id,
         0.3823 * (1 - (pe.embedding <=> q.pv))
       + 0.3873 * (1 - (te.embedding <=> q.tv))
       + 0.2304 * (1 - (le.embedding <=> q.lv)),
         1 - (pe.embedding <=> q.pv),
         1 - (te.embedding <=> q.tv),
         1 - (le.embedding <=> q.lv)
  from q
  join season c             on c.position = q.position and c.team_id <> q.team_id
  join player_embeddings pe on (pe.player_id, pe.start_year) = (c.player_id, p_year)
  join team_embeddings te   on (te.team_id, te.competition_season_id, te.position)
                             = (c.team_id, c.competition_season_id, c.position)
  join league_embeddings le on (le.competition_season_id, le.position)
                             = (c.competition_season_id, c.position)
  order by 2 desc, 1
  limit p_limit;
$$;
comment on function public.similar_players is 'Same-position players most similar to p_player in season p_year, own club excluded. Weights: player 0.3823, team 0.3873, league 0.2304.';

-- ===========================================================================
-- Row Level Security: read-only through the API
-- ===========================================================================

do $$
declare
  t text;
begin
  foreach t in array array[
    'competitions', 'competition_seasons', 'teams', 'players', 'player_team_memberships',
    'player_competition_season_stats', 'scouting_players', 'player_embeddings',
    'team_embeddings', 'league_embeddings'
  ] loop
    execute format('alter table public.%I enable row level security', t);
    execute format('create policy %I on public.%I for select to anon, authenticated using (true)',
                   t || '_read', t);
  end loop;
end
$$;

commit;

-- Summary (expect 10 tables, 1 view, 1 function)
select
  (select count(*) from pg_tables where schemaname = 'public') as tables,
  (select count(*) from pg_views where schemaname = 'public') as views,
  (select count(*) from pg_proc p join pg_namespace n on n.oid = p.pronamespace
    where n.nspname = 'public' and p.proname = 'similar_players') as functions;
