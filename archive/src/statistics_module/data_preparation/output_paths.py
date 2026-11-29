"""Processed output locations derived from configured season start years."""

from pathlib import Path


def processed_root() -> Path:
    return Path(__file__).resolve().parents[3] / "data" / "processed"


def season_directory(year: int) -> Path:
    return processed_root() / str(year)


def combined_directory(years: list[int]) -> Path:
    return processed_root() / "-".join(str(year) for year in years)
