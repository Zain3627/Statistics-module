"""Read config/competitions.toml and resolve module paths."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = MODULE_ROOT / "config" / "competitions.toml"
COMPETITION_TYPES = ("domestic_league", "domestic_cup", "continental_club")


@dataclass(frozen=True)
class Competition:
    slug: str
    name: str
    type: str
    tournament_id: int
    country: str | None = None


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    request_delay_seconds: float
    page_limit: int
    detailed_fields: tuple[str, ...]


@dataclass(frozen=True)
class Historical:
    first_year: int
    competitions: tuple[Competition, ...]


@dataclass(frozen=True)
class Squads:
    leagues: tuple[str, ...]  # domestic league slugs; position + 1 = index shown to the user
    season: int | None = None  # start year whose clubs are loaded (2026 = 2026/27)
    cache_max_age_days: float = 7


@dataclass(frozen=True)
class Scouting:
    season: int  # start year (2026 = 2026/27)
    leagues: tuple[str, ...]
    min_minutes: int = 450


@dataclass(frozen=True)
class Config:
    settings: Settings
    historical: Historical
    # year -> competition slug -> club names skipped on load (every pipeline)
    excluded_clubs: dict[int, dict[str, frozenset[str]]] = field(default_factory=dict)
    squads: Squads = field(default_factory=lambda: Squads(leagues=()))
    scouting: Scouting | None = None

    def competition(self, slug: str) -> Competition:
        for competition in self.historical.competitions:
            if competition.slug == slug:
                return competition
        raise KeyError(slug)


def load_config(path: Path = CONFIG_PATH) -> Config:
    with path.open("rb") as handle:
        raw = tomllib.load(handle)
    settings = raw["settings"]
    historical = raw["historical"]
    competitions = tuple(_competition(entry) for entry in historical["competitions"])
    slugs = [competition.slug for competition in competitions]
    if len(set(slugs)) != len(slugs):
        raise ValueError("historical.competitions has duplicate slugs")
    excluded = {
        int(year): {slug: frozenset(names) for slug, names in by_slug.items()}
        for year, by_slug in raw.get("excluded_clubs", {}).items()
    }
    return Config(
        settings=Settings(
            data_dir=MODULE_ROOT / settings["data_dir"],
            request_delay_seconds=float(settings["request_delay_seconds"]),
            page_limit=int(settings["page_limit"]),
            detailed_fields=tuple(settings["detailed_fields"]),
        ),
        historical=Historical(
            first_year=int(historical["first_year"]),
            competitions=competitions,
        ),
        excluded_clubs=excluded,
        squads=_squads(raw.get("squads", {}), competitions),
        scouting=_scouting(raw["scouting"], competitions) if "scouting" in raw else None,
    )


def season_start_year_from_config(value) -> int:
    """26 -> 2026, 2026 -> 2026 (start year of the 2026/27 season)."""
    year = int(value)
    if 0 <= year < 100:
        return 2000 + year
    if 2000 <= year < 2100:
        return year
    raise ValueError(f"season must be like 26 or 2026, got {value!r}")


def _scouting(section: dict, competitions: tuple[Competition, ...]) -> Scouting:
    types = {competition.slug: competition.type for competition in competitions}
    leagues = tuple(section.get("leagues", []))
    if not leagues:
        raise ValueError("scouting.leagues is empty")
    for slug in leagues:
        if types.get(slug) != "domestic_league":
            raise ValueError(f"scouting.leagues: {slug} is not a domestic_league of [historical]")
    return Scouting(season=season_start_year_from_config(section["season"]), leagues=leagues,
                    min_minutes=int(section.get("min_minutes", 450)))


def _squads(section: dict, competitions: tuple[Competition, ...]) -> Squads:
    types = {competition.slug: competition.type for competition in competitions}
    leagues = tuple(section.get("leagues", []))
    for slug in leagues:
        if slug not in types:
            raise ValueError(f"squads.leagues: {slug} is not a [historical] competition")
        if types[slug] != "domestic_league":
            raise ValueError(f"squads.leagues: {slug} is {types[slug]}, not a domestic_league")
    if len(set(leagues)) != len(leagues):
        raise ValueError("squads.leagues has duplicates")
    season = section.get("season")
    return Squads(leagues=leagues, season=None if season is None else season_start_year_from_config(season),
                  cache_max_age_days=float(section.get("cache_max_age_days", 7)))


def _competition(entry: dict) -> Competition:
    if entry["type"] not in COMPETITION_TYPES:
        raise ValueError(f"{entry['slug']}: type must be one of {COMPETITION_TYPES}")
    return Competition(
        slug=entry["slug"],
        name=entry["name"],
        type=entry["type"],
        tournament_id=int(entry["tournament_id"]),
        country=entry.get("country"),
    )


def last_finished_start_year(today: date | None = None) -> int:
    """Start year of the most recent finished season.

    A season that starts in year Y (Y/Y+1) is treated as finished from July of Y + 1.
    """
    today = today or date.today()
    return today.year - 1 if today.month >= 7 else today.year - 2


def snake_case(name: str) -> str:
    """SofaScore camelCase field -> database column: accurateLongBalls -> accurate_long_balls."""
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()
