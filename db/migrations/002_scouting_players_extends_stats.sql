-- scouting_players becomes an extension of player_competition_season_stats: it keeps
-- the statistics row's key (player_id, team_id, competition_season_id) and only the
-- values the scouting pipeline adds. Dropped because the statistics row already has
-- them: start_year (competition_seasons.start_year), minutes_played and the 10
-- sample_* columns that copied a statistics column unchanged. The 9 sample_* columns
-- that sum two statistics columns stay.
--
-- No data is lost: the migration stops if a scouting row has no statistics row, or
-- if a dropped column differs from the statistics value. Safe to re-run.

do $$
declare
  copied text[] := array['penalty_faced', 'runs_out', 'tackles', 'total_chipped_passes', 'total_contest',
                         'total_cross', 'total_long_balls', 'total_passes', 'total_shots', 'touches'];
  c text;
  differing bigint;
begin
  if not exists (select 1 from information_schema.columns
                  where table_schema = 'public' and table_name = 'scouting_players'
                    and column_name = 'start_year') then
    return;  -- already migrated
  end if;

  if exists (select 1 from public.scouting_players sp
              where not exists (select 1 from public.player_competition_season_stats s
                                 where (s.player_id, s.team_id, s.competition_season_id)
                                     = (sp.player_id, sp.team_id, sp.competition_season_id))) then
    raise exception 'scouting_players has rows without a statistics row; not migrating';
  end if;
  if exists (select 1 from public.scouting_players sp
               join public.competition_seasons cs on cs.id = sp.competition_season_id
              where cs.start_year <> sp.start_year) then
    raise exception 'scouting_players.start_year differs from its competition season; not migrating';
  end if;
  select count(*) into differing
    from public.scouting_players sp
    join public.player_competition_season_stats s using (player_id, team_id, competition_season_id)
   where sp.minutes_played is distinct from s.minutes_played;
  if differing > 0 then
    raise exception 'minutes_played differs from the statistics row in % rows; not migrating', differing;
  end if;
  foreach c in array copied loop
    execute format(
      'select count(*) from public.scouting_players sp
         join public.player_competition_season_stats s using (player_id, team_id, competition_season_id)
        where sp.%I is distinct from s.%I::double precision', 'sample_' || c, c) into differing;
    if differing > 0 then
      raise exception 'sample_% differs from the statistics row in % rows; not migrating', c, differing;
    end if;
  end loop;

  alter table public.scouting_players drop constraint scouting_players_pkey;
  alter table public.scouting_players drop constraint if exists scouting_players_player_id_fkey;
  alter table public.scouting_players drop constraint if exists scouting_players_team_id_fkey;
  alter table public.scouting_players drop constraint if exists scouting_players_competition_season_id_fkey;
  alter table public.scouting_players add primary key (player_id, team_id, competition_season_id);
  alter table public.scouting_players add constraint scouting_players_stats_fkey
    foreign key (player_id, team_id, competition_season_id)
    references public.player_competition_season_stats (player_id, team_id, competition_season_id)
    on delete cascade;

  alter table public.scouting_players drop column start_year, drop column minutes_played;
  foreach c in array copied loop
    execute format('alter table public.scouting_players drop column %I', 'sample_' || c);
  end loop;
end
$$;

comment on table public.scouting_players is 'Extension of player_competition_season_stats for chosen players (domestic club with a team profile, known position, at least min_minutes): one row per chosen statistics row, at most one per player and season. Holds only the scouting values; the statistics come from the referenced row.';

-- The season now comes from competition_seasons.
create or replace function public.similar_players(p_player bigint, p_year smallint, p_limit int default 10)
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
