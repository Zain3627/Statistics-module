-- Wipe the Supabase project: every table, view, sequence, function and custom
-- type in the public schema, plus all auth users.
--
-- Run with:  .venv/bin/python -m statistics_module.db reset --yes
-- or paste into the Supabase dashboard SQL editor.
--
-- DROP ... CASCADE also removes the policies, triggers, constraints and
-- indexes attached to each object. Objects that belong to an extension
-- (e.g. pgvector) are skipped. Storage buckets and files are not touched.
-- This cannot be undone.

begin;

do $$
declare
  names text[];
  name text;
begin
  -- Names are collected first so that later CASCADE drops cannot break the loop.

  -- Views and materialized views
  select coalesce(array_agg(format('drop %s if exists %I.%I cascade',
           case c.relkind when 'v' then 'view' else 'materialized view' end,
           n.nspname, c.relname)), '{}')
    into names
    from pg_class c
    join pg_namespace n on n.oid = c.relnamespace
   where n.nspname = 'public'
     and c.relkind in ('v', 'm')
     and not exists (select 1 from pg_depend d where d.objid = c.oid and d.deptype = 'e');
  foreach name in array names loop
    execute name;
  end loop;

  -- Tables (ordinary, partitioned, foreign)
  select coalesce(array_agg(format('%I.%I', n.nspname, c.relname)), '{}')
    into names
    from pg_class c
    join pg_namespace n on n.oid = c.relnamespace
   where n.nspname = 'public'
     and c.relkind in ('r', 'p', 'f')
     and not c.relispartition
     and not exists (select 1 from pg_depend d where d.objid = c.oid and d.deptype = 'e');
  foreach name in array names loop
    execute format('drop table if exists %s cascade', name);
  end loop;

  -- Remaining standalone sequences
  select coalesce(array_agg(format('%I.%I', n.nspname, c.relname)), '{}')
    into names
    from pg_class c
    join pg_namespace n on n.oid = c.relnamespace
   where n.nspname = 'public'
     and c.relkind = 'S'
     and not exists (select 1 from pg_depend d where d.objid = c.oid and d.deptype = 'e');
  foreach name in array names loop
    execute format('drop sequence if exists %s cascade', name);
  end loop;

  -- Functions, procedures and aggregates (also drops triggers that call them,
  -- e.g. a handle_new_user trigger on auth.users)
  select coalesce(array_agg(format('%I.%I(%s)', n.nspname, p.proname,
           pg_get_function_identity_arguments(p.oid))), '{}')
    into names
    from pg_proc p
    join pg_namespace n on n.oid = p.pronamespace
   where n.nspname = 'public'
     and not exists (select 1 from pg_depend d where d.objid = p.oid and d.deptype = 'e');
  foreach name in array names loop
    execute format('drop routine if exists %s cascade', name);
  end loop;

  -- Custom types: enums, domains, ranges and standalone composite types
  select coalesce(array_agg(format('%I.%I', n.nspname, t.typname)), '{}')
    into names
    from pg_type t
    join pg_namespace n on n.oid = t.typnamespace
    left join pg_class c on c.oid = t.typrelid
   where n.nspname = 'public'
     and (t.typtype in ('e', 'd', 'r') or (t.typtype = 'c' and c.relkind = 'c'))
     and not exists (select 1 from pg_depend d where d.objid = t.oid and d.deptype = 'e');
  foreach name in array names loop
    execute format('drop type if exists %s cascade', name);
  end loop;
end
$$;

-- All user accounts (cascades to identities, sessions and refresh tokens)
delete from auth.users;

commit;

-- What is left (all counts should be 0)
select
  (select count(*) from pg_class c join pg_namespace n on n.oid = c.relnamespace
    where n.nspname = 'public' and c.relkind in ('r', 'p', 'f', 'v', 'm', 'S')
      and not exists (select 1 from pg_depend d where d.objid = c.oid and d.deptype = 'e')) as public_relations,
  (select count(*) from pg_proc p join pg_namespace n on n.oid = p.pronamespace
    where n.nspname = 'public'
      and not exists (select 1 from pg_depend d where d.objid = p.oid and d.deptype = 'e')) as public_functions,
  (select count(*) from auth.users) as auth_users;
