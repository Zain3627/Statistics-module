"""Coach trait search from the command line.

Run from statistics-module:
    .venv/bin/python -m statistics_module.trait_search --list-traits --position M
    .venv/bin/python -m statistics_module.trait_search --position M \
        --trait key_passes_per90:3 --trait pass_accuracy:2 \
        --trait possession_losses_per100_touches:1 --trait passes_per90:high:2

A trait is written trait[:high|low][:weight]. Style traits need high or low;
the weight is a whole number 1–5 (default 1).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .catalogue import GROUP_ORDER, GROUPS, POSITION_NAMES, is_style, traits_for_position
from .engine import Filters, Rule, TraitSearch


def parse_rule(text: str) -> Rule:
    parts = text.split(":")
    trait, end, weight = parts[0], None, 1
    for part in parts[1:]:
        if part in {"high", "low"}:
            end = part
        elif part.isdigit():
            weight = int(part)
        else:
            raise argparse.ArgumentTypeError(f"Bad trait part {part!r} in {text!r}")
    return Rule(trait, weight, end)


def list_traits(position: str) -> None:
    traits = traits_for_position(position)
    print(f"{len(traits)} searchable traits for {POSITION_NAMES[position]}")
    for group in GROUP_ORDER:
        members = [t for t in traits if GROUPS[t.category] == group]
        if not members:
            continue
        print(f"\n{group}")
        for trait in members:
            kind = "style (choose high or low)" if is_style(trait) else f"{trait.default_direction} is better"
            print(f"  {trait.key:36s} {trait.label}  [{kind}]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Coach trait search (v2, 2025 cohort)")
    parser.add_argument("--position", required=True, choices=("G", "D", "M", "F"))
    parser.add_argument("--list-traits", action="store_true")
    parser.add_argument("--trait", action="append", type=parse_rule, default=[])
    parser.add_argument("--view", choices=("all", "own"), default="all")
    parser.add_argument("--league", action="append")
    parser.add_argument("--min-age", type=float)
    parser.add_argument("--max-age", type=float)
    parser.add_argument("--max-value", type=float)
    parser.add_argument("--foot", choices=("Left", "Right"))
    parser.add_argument("--min-minutes", type=float)
    parser.add_argument("--min-height", type=float)
    parser.add_argument("--exclude-team")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--details", type=int, default=5, help="Print insights for the top N players")
    parser.add_argument("--json", type=Path, help="Write the full result to this JSON file")
    args = parser.parse_args()
    if args.list_traits:
        list_traits(args.position)
        return
    if not args.trait:
        parser.error("Give at least one --trait (see --list-traits)")
    filters = Filters(leagues=args.league, min_age=args.min_age, max_age=args.max_age, max_value=args.max_value,
                      foot=args.foot, min_minutes=args.min_minutes, min_height=args.min_height,
                      exclude_team_id=args.exclude_team)
    try:
        result = TraitSearch.from_directory().search(args.position, args.trait, view=args.view,
                                                     filters=filters, limit=args.limit)
    except ValueError as error:
        parser.error(str(error))
    print("Search: " + ", ".join(f"{r['label']} ({r['direction']}, {r['share']}%)" for r in result.rules))
    print(result.table.to_string(index=False))
    if result.removed:
        print("\nRemoved:")
        for reason, count in sorted(result.removed.items(), key=lambda item: -item[1]):
            print(f"  {count:5d}  {reason}")
    print("\nNotes:")
    for note in result.notes:
        print(f"  - {note}")
    for record in result.players[:args.details]:
        print(f"\n#{record['rank']} {record['player_name']} ({record['team_name']}) score {record['score']}")
        for title in ("strengths", "weak_points", "hidden_risks", "warnings", "team_notes"):
            for line in record[title]:
                print(f"  {title.replace('_', ' ')}: {line}")
        print("  team style: " + ", ".join(f"{k} {v}" for k, v in record["team_style"].items()))
    if args.json:
        args.json.write_text(json.dumps(dict(rules=result.rules, removed=result.removed, notes=result.notes,
                                             players=result.players), indent=2, default=str), encoding="utf-8")
        print(f"\nSaved {args.json}")


if __name__ == "__main__":
    main()
