"""Fill blank positions in the team-embedding positions supplement.

Run from statistics-module:
    python -m statistics_module.team_embedding.research_positions [--offline] [--limit N]

Only rows whose ``player_position`` is blank are touched; researched rows are
never overwritten. Positions come first from local prepared metadata, then from
SofaScore's public player endpoint (the same provider and player IDs as the
season exports). Every filled row records its ``source_url`` and a note.
Progress is saved periodically so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from datetime import date
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from statistics_module.data_preparation.sofascore_requests import SofaScoreRequests
from statistics_module.team_embedding.pipeline import (
    POSITIONS, SUPPLEMENT_FIELDS, read_rows, write_rows,
)

API = "https://api.sofascore.com/api/v1/player/{player_id}"
PAGE = "https://www.sofascore.com/football/player/{slug}/{player_id}"


def offline_positions(prepared: Path) -> dict[str, str]:
    if not prepared.is_file():
        return {}
    with prepared.open(newline="", encoding="utf-8-sig") as stream:
        return {
            row["player_id"].strip(): row.get("player_position", "").strip().upper()
            for row in csv.DictReader(stream)
            if row.get("player_position", "").strip().upper() in POSITIONS
        }


def fetch_position(client: SofaScoreRequests, player_id: str) -> tuple[str, str, str]:
    """Return (position, source_url, detail); position is blank when unresolved."""
    url = API.format(player_id=player_id)
    try:
        response = client.get(url)
    except PermissionError:
        raise
    except Exception as error:  # 404s, exhausted retries, malformed JSON
        return "", url, f"api error: {error}"
    player = response.json().get("player", {})
    position = str(player.get("position") or "").strip().upper()
    detailed = ",".join(player.get("positionsDetailed") or [])
    page = PAGE.format(slug=player.get("slug") or "player", player_id=player_id)
    if position not in POSITIONS:
        return "", page, f"api returned position {position!r}"
    return position, page, detailed


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--offline", action="store_true", help="Only use local prepared metadata")
    parser.add_argument("--limit", type=int, default=None, help="Maximum API lookups this run")
    parser.add_argument("--request-delay", type=float, default=3.0)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--import-file", type=Path, default=None,
                        help="Merge a hand-filled sheet (player_id, player_position, source_url, notes); fills blanks only")
    args = parser.parse_args()

    supplement = root / "data/processed" / str(args.year) / "players_position.csv"
    archive = root / "data/researched" / f"players_position_{args.year}.csv"
    rows = read_rows(supplement)
    for row in rows:
        for field in SUPPLEMENT_FIELDS:
            row.setdefault(field, "")
    today = date.today().isoformat()

    def save() -> None:
        write_rows(supplement, rows, SUPPLEMENT_FIELDS)
        archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(supplement, archive)

    if args.import_file:
        manual = {r["player_id"].strip(): r for r in read_rows(args.import_file)}
        invalid = [pid for pid, r in manual.items()
                   if r.get("player_position", "").strip() and r["player_position"].strip().upper() not in POSITIONS]
        if invalid:
            raise SystemExit(f"Positions must be G, D, M or F; fix player IDs: {', '.join(invalid)}")
        imported = 0
        known_ids = {row["player_id"].strip() for row in rows}
        for pid, entry in manual.items():
            if pid not in known_ids:  # e.g. leagues added after the supplement was created
                rows.append(dict(player_id=pid, player_name=entry.get("player_name", ""),
                                 player_position="", source_url="", notes="needs research"))
        for row in rows:
            entry = manual.get(row["player_id"].strip())
            position = (entry or {}).get("player_position", "").strip().upper()
            if position and not row["player_position"].strip():
                row["player_position"] = position
                row["source_url"] = entry.get("source_url", "").strip() or "manual research"
                row["notes"] = entry.get("notes", "").strip() or f"manual research imported {today}"
                imported += 1
        save()
        remaining = sum(not row["player_position"].strip() for row in rows)
        print(f"imported {imported}; blank positions remaining: {remaining}\nsaved: {supplement}\ncopy:  {archive}")
        return

    local = offline_positions(root / "data/processed" / str(args.year) / "player_prepared.csv")
    filled_local = 0
    for row in rows:
        if not row["player_position"].strip() and row["player_id"].strip() in local:
            row["player_position"] = local[row["player_id"].strip()]
            row["source_url"] = f"data/processed/{args.year}/player_prepared.csv"
            row["notes"] = f"player_prepared metadata {today}"
            filled_local += 1
    save()
    print(f"offline: filled {filled_local}")

    if args.offline:
        return
    client = SofaScoreRequests(delay=args.request_delay)
    pending = [row for row in rows if not row["player_position"].strip()]
    if args.limit is not None:
        pending = pending[:args.limit]
    filled = unresolved = 0
    try:
        for index, row in enumerate(pending, 1):
            position, source, detail = fetch_position(client, row["player_id"].strip())
            if position:
                row["player_position"] = position
                row["source_url"] = source
                row["notes"] = f"sofascore player API {today}; detailed: {detail}"
                filled += 1
            else:
                row["notes"] = f"needs research ({detail})"
                unresolved += 1
            if index % args.save_every == 0:
                save()
                print(f"{index}/{len(pending)}: filled {filled}, unresolved {unresolved}", flush=True)
    finally:
        save()
    remaining = sum(not row["player_position"].strip() for row in rows)
    print(f"api: filled {filled}, unresolved {unresolved}; blank positions remaining: {remaining}")
    print(f"saved: {supplement}\ncopy:  {archive}")


if __name__ == "__main__":
    main()
