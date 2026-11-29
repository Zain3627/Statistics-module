-- The frozen trained models are only applied to new seasons, so scouting_players
-- has no train/validation/test split. Safe: the table is filled per season by the
-- scouting pipeline.
alter table public.scouting_players drop column if exists split;
