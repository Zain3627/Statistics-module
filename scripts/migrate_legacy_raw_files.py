"""One-time move of the old raw statistics files into the new layout.

    data/<competition>/<prefix>_<yy>_<yy>_players.csv  ->  data/raw/<20yy>/<competition>.csv

Each file is copied to the new path, then the old competition folder is moved
to archive/data/<competition>/. Nothing is deleted. Existing new-layout files
are never overwritten.

    .venv/bin/python scripts/migrate_legacy_raw_files.py          # dry run
    .venv/bin/python scripts/migrate_legacy_raw_files.py --apply
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ARCHIVE = ROOT / "archive" / "data"
PATTERN = re.compile(r"^.+_(\d{2})_(\d{2})_players\.csv$")
NOT_COMPETITIONS = {"raw", "processed", "heatmaps", "researched", "manual", "models"}


def plan() -> list[tuple[Path, Path]]:
    moves = []
    for folder in sorted(p for p in DATA.iterdir() if p.is_dir() and p.name not in NOT_COMPETITIONS):
        for file in sorted(folder.glob("*_players.csv")):
            match = PATTERN.match(file.name)
            if match:
                moves.append((file, DATA / "raw" / f"20{match.group(1)}" / f"{folder.name}.csv"))
    return moves


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    moves = plan()
    folders = sorted({source.parent for source, _ in moves})
    for source, target in moves:
        note = "  (exists, kept)" if target.exists() else ""
        print(f"{source.relative_to(ROOT)} -> {target.relative_to(ROOT)}{note}")
    print(f"\n{len(moves)} files; folders to archive: {', '.join(f.name for f in folders)}")
    if not args.apply:
        print("Dry run. Re-run with --apply.")
        return
    for source, target in moves:
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)  # keeps the scrape time (used as captured_at)
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    for folder in folders:
        destination = ARCHIVE / folder.name
        if destination.exists():
            raise SystemExit(f"{destination} already exists; move {folder} by hand.")
        shutil.move(str(folder), str(destination))
    print("Done.")


if __name__ == "__main__":
    main()
