"""Label-free default weights for player/team/league similarity search (NSGA-II).

Run: python -m statistics_module.team_embedding.weight_optimization

For each position the search score is ``w_p*cos_player + w_t*cos_team + w_l*cos_league``.
Every weight set is judged on the top-10 lists it produces (own club excluded):

* cos_player, cos_team, cos_league: mean cosine of the list (higher is better);
* club_red / league_red: (10 - distinct clubs or leagues) / 10 (lower is better).

Three designs use the first 3, 4 or all 5 goals. NSGA-II finds the Pareto front
("Group 1"); one weight set is then picked as the one closest to the ideal point.
The ``shared`` pick divides all three cosine misses by one common spread so that a
tiny league-cosine difference keeps its true size; ``stretched`` (every goal divided
by its own spread) is reported only as a comparison. An exhaustive grid checks
that NSGA-II found the same front. There are no ground-truth similarity labels.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .search import COMPONENTS, component_dimensions, context_similar_players
from .weight_trials import WEIGHTS

LIMIT = 10
GOALS = ("cos_player", "cos_team", "cos_league", "club_red", "league_red")
MAXIMISE = {"cos_player": True, "cos_team": True, "cos_league": True, "club_red": False, "league_red": False}
COSINE_GOALS = ("cos_player", "cos_team", "cos_league")
DESIGNS = {"3obj": GOALS[:3], "4obj": GOALS[:4], "5obj": GOALS}
METHODS = ("shared", "stretched")
FIT_SPLITS = ("train", "validation")
CHECK_SPLITS = ("test",)
SETTINGS = {
    "population": 40, "generations": 60, "seeds": [0, 1, 2, 3, 4],
    "mutation_sigma": 0.05, "mutation_rate": 1 / 3, "grid_step": 0.02, "limit": LIMIT,
    "fit_query_splits": list(FIT_SPLITS), "check_query_splits": list(CHECK_SPLITS),
    "candidates": "all splits, same position, query's own club excluded",
}
WEIGHT_COLUMNS = ["w_player", "w_team", "w_league"]


# ----------------------------------------------------------------------------- evaluation
def normalise_weights(genes) -> np.ndarray:
    """Clip to >= 0 and rescale to sum 1 (all-zero becomes equal weights)."""
    values = np.clip(np.asarray(genes, dtype=float), 0, None)
    total = values.sum()
    return np.full(len(values), 1 / len(values)) if total <= 0 else values / total


def redundancy(ids: np.ndarray) -> np.ndarray:
    """Per row: (list length - distinct values) / list length."""
    ids = np.asarray(ids)
    ordered = np.sort(ids, axis=1)
    distinct = 1 + (np.diff(ordered, axis=1) != 0).sum(axis=1)
    return (ids.shape[1] - distinct) / ids.shape[1]


@dataclass
class PositionData:
    """Cosine matrices and club/league codes for one position, built once."""

    position: str
    cosines: dict[str, np.ndarray]
    team: np.ndarray
    league: np.ndarray
    split: np.ndarray
    cache: dict = field(default_factory=dict, repr=False)

    def queries(self, splits) -> np.ndarray:
        rows = np.flatnonzero(np.isin(self.split, list(splits)))
        if not len(rows):
            raise ValueError(f"No {self.position} query players in splits {list(splits)}")
        return rows

    def evaluate(self, weights, splits=FIT_SPLITS, limit: int = LIMIT) -> dict[str, float]:
        """Run the search for every query player and average the five goals."""
        w = normalise_weights(weights)
        key = (tuple(np.round(w, 6)), tuple(splits), limit)
        if key in self.cache:
            return self.cache[key]
        rows = self.queries(splits)
        score = sum(np.float32(w[i]) * self.cosines[name][rows] for i, name in enumerate(COMPONENTS))
        banned = self.team[rows][:, None] == self.team[None, :]   # own club, including the player
        if ((~banned).sum(axis=1) < limit).any():
            raise ValueError(f"Some {self.position} players have fewer than {limit} candidates")
        score = np.where(banned, -np.inf, score)
        top = np.argpartition(-score, limit - 1, axis=1)[:, :limit]
        picked = (rows[:, None], top)
        result = {f"cos_{name}": float(self.cosines[name][picked].astype(np.float64).mean()) for name in COMPONENTS}
        result["club_red"] = float(redundancy(self.team[top]).mean())
        result["league_red"] = float(redundancy(self.league[top]).mean())
        self.cache[key] = result
        return result


class CombinedData:
    """All positions judged together for one shared weight set.

    Every query player still gets a same-position top-10 list; goals are averaged
    over all query players, so each position counts by its number of players.
    """

    position = "ALL"

    def __init__(self, parts: dict[str, PositionData]):
        self.parts = parts

    def queries(self, splits) -> np.ndarray:
        return np.concatenate([part.queries(splits) for part in self.parts.values()])

    def evaluate(self, weights, splits=FIT_SPLITS, limit: int = LIMIT) -> dict[str, float]:
        results = [part.evaluate(weights, splits, limit) for part in self.parts.values()]
        counts = [len(part.queries(splits)) for part in self.parts.values()]
        return {goal: float(np.average([r[goal] for r in results], weights=counts)) for goal in GOALS}


def load_positions(data: pd.DataFrame) -> dict[str, PositionData]:
    dimensions = component_dimensions(data)
    required = {"player_id", "player_position", "team_id", "competition", "split"}
    if not required.issubset(data):
        raise ValueError(f"CSV missing columns: {sorted(required - set(data))}")
    if data.player_id.duplicated().any():
        raise ValueError("Player IDs must be unique")
    positions = {}
    for position, group in data.groupby("player_position", sort=True):
        cosines = {}
        for name in COMPONENTS:
            vectors = group[dimensions[name]].to_numpy(dtype=np.float64)
            if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-3):
                raise ValueError(f"{name} embeddings must be finite unit vectors")
            cosines[name] = (vectors @ vectors.T).astype(np.float32)
        positions[position] = PositionData(
            position, cosines, pd.factorize(group.team_id.astype(str))[0], pd.factorize(group.competition)[0],
            group.split.to_numpy())
    return positions


# ----------------------------------------------------------------------------- NSGA-II
def as_maximised(values: np.ndarray, goals) -> np.ndarray:
    """Flip 'lower is better' goals so every column is maximised."""
    return values * np.array([1.0 if MAXIMISE[g] else -1.0 for g in goals])


def dominates(a: np.ndarray, b: np.ndarray) -> bool:
    """a dominates b: at least as good everywhere, strictly better somewhere (maximised values)."""
    return bool((a >= b).all() and (a > b).any())


def non_dominated_sort(values: np.ndarray) -> list[list[int]]:
    """Fronts (Group 1, Group 2, ...) of maximised objective rows."""
    n = len(values)
    beaten_by = [set() for _ in range(n)]
    count = np.zeros(n, dtype=int)
    for i in range(n):
        for j in range(n):
            if i != j and dominates(values[i], values[j]):
                beaten_by[i].add(j)
                count[j] += 1
    fronts, current = [], [i for i in range(n) if count[i] == 0]
    while current:
        fronts.append(current)
        following = []
        for i in current:
            for j in beaten_by[i]:
                count[j] -= 1
                if count[j] == 0:
                    following.append(j)
        current = sorted(following)
    return fronts


def crowding_distance(values: np.ndarray) -> np.ndarray:
    """Isolation of each member of one front; the two ends of every goal get infinity."""
    n, goals = values.shape
    distance = np.zeros(n)
    if n <= 2:
        return np.full(n, np.inf)
    for g in range(goals):
        order = np.argsort(values[:, g], kind="stable")
        distance[order[0]] = distance[order[-1]] = np.inf
        spread = values[order[-1], g] - values[order[0], g]
        if spread > 0:
            distance[order[1:-1]] += (values[order[2:], g] - values[order[:-2], g]) / spread
    return distance


def rank_and_crowding(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rank = np.zeros(len(values), dtype=int)
    crowd = np.zeros(len(values))
    for number, front in enumerate(non_dominated_sort(values), start=1):
        rank[front] = number
        crowd[front] = crowding_distance(values[front])
    return rank, crowd


def tournament(rank, crowd, rng) -> int:
    """Duel: lower group wins; same group -> less crowded wins; full tie -> random."""
    a, b = rng.choice(len(rank), size=2, replace=False)
    if rank[a] != rank[b]:
        return int(a if rank[a] < rank[b] else b)
    if crowd[a] != crowd[b]:
        return int(a if crowd[a] > crowd[b] else b)
    return int(a if rng.random() < 0.5 else b)


def make_child(p1, p2, rng, sigma: float, rate: float) -> np.ndarray:
    alpha = rng.random()
    child = alpha * p1 + (1 - alpha) * p2                      # blend crossover
    mutate = rng.random(len(child)) < rate
    child = child + mutate * rng.normal(0, sigma, len(child))  # small random change
    return normalise_weights(child)


def survive(values: np.ndarray, size: int) -> list[int]:
    """Elitist survival: fill by fronts, trim the last front by crowding distance."""
    kept = []
    for front in non_dominated_sort(values):
        if len(kept) + len(front) <= size:
            kept.extend(front)
            continue
        crowd = crowding_distance(values[front])
        order = sorted(range(len(front)), key=lambda k: (-crowd[k], front[k]))
        kept.extend(front[k] for k in order[: size - len(kept)])
        break
    return kept


def nsga2(objective, goals, *, population: int, generations: int, seed: int,
          sigma: float = 0.05, rate: float = 1 / 3, n_weights: int = 3) -> pd.DataFrame:
    """Return the final Group 1 (weights + objective values) of one NSGA-II run."""
    rng = np.random.default_rng(seed)
    corners = list(np.eye(n_weights))
    pop = np.array(corners + [normalise_weights(g) for g in rng.dirichlet(np.ones(n_weights), population - len(corners))])

    def score(weights):
        return np.array([[objective(w)[g] for g in goals] for w in weights])

    raw = score(pop)
    for _ in range(generations):
        rank, crowd = rank_and_crowding(as_maximised(raw, goals))
        children = np.array([make_child(pop[tournament(rank, crowd, rng)], pop[tournament(rank, crowd, rng)],
                                        rng, sigma, rate) for _ in range(population)])
        merged = np.vstack([pop, children])
        merged_raw = np.vstack([raw, score(children)])
        kept = survive(as_maximised(merged_raw, goals), population)
        pop, raw = merged[kept], merged_raw[kept]
    first = non_dominated_sort(as_maximised(raw, goals))[0]
    return to_frame(pop[first], raw[first], goals)


def to_frame(weights: np.ndarray, raw: np.ndarray, goals) -> pd.DataFrame:
    frame = pd.DataFrame(np.round(weights, 6), columns=WEIGHT_COLUMNS)
    frame[list(goals)] = raw
    return frame


def pareto_filter(frame: pd.DataFrame, goals) -> pd.DataFrame:
    """Keep non-dominated rows (duplicate weights removed)."""
    frame = frame.drop_duplicates(WEIGHT_COLUMNS).reset_index(drop=True)
    first = non_dominated_sort(as_maximised(frame[list(goals)].to_numpy(dtype=float), goals))[0]
    return frame.iloc[sorted(first)].sort_values(WEIGHT_COLUMNS, ascending=False).reset_index(drop=True)


def simplex_grid(step: float) -> np.ndarray:
    n = round(1 / step)
    return np.array([(a / n, b / n, (n - a - b) / n) for a in range(n + 1) for b in range(n + 1 - a)])


def grid_front(objective, goals, step: float) -> pd.DataFrame:
    weights = simplex_grid(step)
    raw = np.array([[objective(w)[g] for g in goals] for w in weights])
    return pareto_filter(to_frame(weights, raw, goals), goals)


# ----------------------------------------------------------------------------- final pick
def closest_to_ideal(front: pd.DataFrame, goals, method: str = "shared") -> tuple[int, np.ndarray]:
    """Index of the member closest to the ideal point, plus every member's distance.

    shared: the three cosine misses are divided by one common number (the largest
    cosine spread in Group 1); redundancy misses by their own spread.
    stretched: every miss divided by its own spread (each goal squeezed to 0-1).
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}")
    values = as_maximised(front[list(goals)].to_numpy(dtype=float), goals)
    best, worst = values.max(axis=0), values.min(axis=0)
    miss = best - values
    divisor = best - worst
    if method == "shared":
        cosine = [i for i, g in enumerate(goals) if g in COSINE_GOALS]
        divisor[cosine] = divisor[cosine].max()
    divisor = np.where(divisor > 0, divisor, 1.0)
    distance = np.sqrt(((miss / divisor) ** 2).sum(axis=1))
    return int(np.argmin(distance)), distance


# ----------------------------------------------------------------------------- run
def weights_dict(row) -> dict[str, float]:
    return {name: round(float(row[f"w_{name}"]), 4) for name in COMPONENTS}


def evaluate_both(data: PositionData, weights) -> dict:
    return {"fit": data.evaluate(weights, FIT_SPLITS), "test": data.evaluate(weights, CHECK_SPLITS)}


def optimise_position(data: PositionData, goals, settings: dict) -> dict:
    objective = data.evaluate
    runs = [nsga2(objective, goals, population=settings["population"], generations=settings["generations"],
                  seed=seed, sigma=settings["mutation_sigma"], rate=settings["mutation_rate"]).assign(seed=seed)
            for seed in settings["seeds"]]
    front = pareto_filter(pd.concat(runs, ignore_index=True).drop(columns="seed"), goals)
    grid = grid_front(objective, goals, settings["grid_step"])
    result = {"front": front, "chosen": {}, "seed_picks": [], "grid_check": {}}
    for method in METHODS:
        index, distance = closest_to_ideal(front, goals, method)
        front[f"distance_{method}"] = distance
        weights = front.loc[index, WEIGHT_COLUMNS].to_numpy(dtype=float)
        result["chosen"][method] = {"weights": weights_dict(front.loc[index]), **evaluate_both(data, weights)}
        grid_index, _ = closest_to_ideal(grid, goals, method)
        grid_weights = grid.loc[grid_index, WEIGHT_COLUMNS].to_numpy(dtype=float)
        result["grid_check"][method] = {
            "grid_weights": weights_dict(grid.loc[grid_index]),
            "l1_difference": round(float(np.abs(grid_weights - weights).sum()), 4),
        }
    for seed, run in zip(settings["seeds"], runs):
        index, _ = closest_to_ideal(run, goals, "shared")
        result["seed_picks"].append({"seed": seed, "weights": weights_dict(run.loc[index])})
    result["grid_check"]["grid_front_size"] = len(grid)
    result["front_size"] = len(front)
    return result


def baselines(data: PositionData) -> dict:
    presets = {"equal": (1 / 3, 1 / 3, 1 / 3), **WEIGHTS}
    return {name: {"weights": dict(zip(COMPONENTS, map(float, w))), **evaluate_both(data, w)}
            for name, w in presets.items()}


def run(csv_path: Path, out_dir: Path, designs=tuple(DESIGNS), settings: dict | None = None,
        scope: str = "per-position") -> dict:
    """scope: 'per-position' (one weight set per G/D/M/F) or 'single' (one set for all positions)."""
    settings = {**SETTINGS, **(settings or {}), "scope": scope}
    data = pd.read_csv(csv_path)
    positions = load_positions(data)
    if scope == "single":
        positions = {"ALL": CombinedData(positions)}
    elif scope != "per-position":
        raise ValueError(f"Unknown scope {scope!r}")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"source": csv_path.name, "goals": {g: "max" if MAXIMISE[g] else "min" for g in GOALS},
               "settings": settings, "designs": {}, "baselines": {}}
    for position, pdata in positions.items():
        summary["baselines"][position] = baselines(pdata)
    for design in designs:
        goals = DESIGNS[design]
        summary["designs"][design] = {"goals": list(goals), "positions": {}}
        for position, pdata in positions.items():
            result = optimise_position(pdata, goals, settings)
            name = f"front_{design}_{position}.csv"
            result.pop("front").assign(design=design, position=position).to_csv(out_dir / name, index=False)
            summary["designs"][design]["positions"][position] = {**result, "front_file": name}
            chosen = result["chosen"]["shared"]["weights"]
            print(f"{design} {position}: shared {tuple(chosen.values())} | "
                  f"stretched {tuple(result['chosen']['stretched']['weights'].values())} | "
                  f"grid L1 {result['grid_check']['shared']['l1_difference']}")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(summary, data, out_dir)
    return summary


# ----------------------------------------------------------------------------- report
def _fmt(weights: dict) -> str:
    return "(" + ", ".join(f"{weights[name]:.2f}" for name in COMPONENTS) + ")"


def _goal_line(values: dict) -> str:
    return " | ".join(f"{values[g]:.3f}" for g in GOALS)


def write_report(summary: dict, data: pd.DataFrame, out_dir: Path, example_player: int = 750) -> None:
    lines = ["# Default weight optimisation (NSGA-II) — results", "",
             f"Source: `{summary['source']}`. Generated by `python -m statistics_module.team_embedding.weight_optimization`.",
             "Weights are (player, team, league). Goals are averaged over the top-10 lists of every query player "
             "(own club excluded); `fit` = train + validation queries, `test` = test queries. No ground-truth labels exist: "
             "these are trade-offs between the measured goals, not accuracy.", "",
             "## Chosen default weights (shared pick)", "",
             "| Design | " + " | ".join(summary["baselines"]) + " |", "|---|" + "---|" * len(summary["baselines"])]
    for design, block in summary["designs"].items():
        lines.append(f"| {design} | " + " | ".join(_fmt(block["positions"][p]["chosen"]["shared"]["weights"])
                                                  for p in summary["baselines"]) + " |")
    lines += ["", "## Stretched pick (comparison only)", "",
              "| Design | " + " | ".join(summary["baselines"]) + " |", "|---|" + "---|" * len(summary["baselines"])]
    for design, block in summary["designs"].items():
        lines.append(f"| {design} | " + " | ".join(_fmt(block["positions"][p]["chosen"]["stretched"]["weights"])
                                                  for p in summary["baselines"]) + " |")
    lines += ["", "## Goal values (fit / test)", "",
              "| Design | Pos | Weights | Split | cos_player | cos_team | cos_league | club_red | league_red |",
              "|---|---|---|---|---|---|---|---|---|"]
    for position, presets in summary["baselines"].items():
        for name in ("equal", "w0_player_only"):
            for split in ("fit", "test"):
                lines.append(f"| baseline {name} | {position} | {_fmt(presets[name]['weights'])} | {split} | "
                             f"{_goal_line(presets[name][split])} |")
        for design, block in summary["designs"].items():
            chosen = block["positions"][position]["chosen"]["shared"]
            for split in ("fit", "test"):
                lines.append(f"| {design} | {position} | {_fmt(chosen['weights'])} | {split} | {_goal_line(chosen[split])} |")
    lines += ["", "## NSGA-II checks", "",
              "| Design | Pos | Group 1 size | Grid front size | Grid pick (shared) | L1 vs NSGA-II pick | Seed picks (shared) |",
              "|---|---|---|---|---|---|---|"]
    for design, block in summary["designs"].items():
        for position, result in block["positions"].items():
            seeds = ", ".join(_fmt(s["weights"]) for s in result["seed_picks"])
            lines.append(f"| {design} | {position} | {result['front_size']} | {result['grid_check']['grid_front_size']} | "
                         f"{_fmt(result['grid_check']['shared']['grid_weights'])} | "
                         f"{result['grid_check']['shared']['l1_difference']} | {seeds} |")
    if data.player_id.eq(example_player).any():
        position = data.loc[data.player_id.eq(example_player), "player_position"].iloc[0]
        name = data.loc[data.player_id.eq(example_player), "player_name"].iloc[0]
        block_key = position if position in summary["baselines"] else "ALL"
        lines += ["", f"## Example: {name} (player {example_player}, {position})", ""]
        variants = {"equal (1/3 each)": {n: 1 / 3 for n in COMPONENTS}}
        variants.update({design: block["positions"][block_key]["chosen"]["shared"]["weights"]
                         for design, block in summary["designs"].items()})
        for label, weights in variants.items():
            trial = data.copy()
            for component in COMPONENTS:
                trial[f"{component}_weight"] = weights[component]
            top = context_similar_players(trial, example_player)
            lines += [f"**{label}** {_fmt(weights)}: " + ", ".join(
                f"{r.player_name} ({r.team_name})" for r in top.itertuples()), ""]
    lines += ["## Limitations", "",
              "- No labelled similarity exists; the chosen point is the most balanced trade-off of the measured goals.",
              "- The final pick treats the goals as equally important after the divisors (shared: one divisor for all "
              "cosines, own spread for each redundancy goal).",
              f"- {_league_cosine_range(data)}", ""]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def _league_cosine_range(data: pd.DataFrame) -> str:
    """Measured spread of league cosines between different leagues (same position), for the report."""
    columns = component_dimensions(data)["league"]
    values = []
    for _, group in data.groupby("player_position"):
        vectors = group.drop_duplicates("competition")[columns].to_numpy(dtype=float)
        if len(vectors) > 1:
            cosines = vectors @ vectors.T
            values.extend(cosines[np.triu_indices(len(vectors), 1)])
    if not values:
        return "League cosines could not be measured (one league per position)."
    low, high = float(np.min(values)), float(np.max(values))
    note = ("so the league weight mostly acts as a tie-breaker" if high - low < 0.1
            else "so the league weight can change rankings strongly")
    return f"League cosines between different leagues range from {low:.2f} to {high:.2f} (same league = 1.00), {note}."


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description="NSGA-II default weights for player/team/league search")
    parser.add_argument("--csv", type=Path, default=root / "data/processed/2025/final_similarity_search_embeddings.csv")
    parser.add_argument("--out", type=Path, help="Output folder (default: weight_optimization or weight_optimization_single)")
    parser.add_argument("--scope", choices=("per-position", "single"), default="per-position",
                        help="One weight set per position, or a single set for all positions")
    parser.add_argument("--designs", default=",".join(DESIGNS), help="Comma list of 3obj, 4obj, 5obj")
    parser.add_argument("--seed", type=int, action="append", help="Override seeds (repeatable)")
    parser.add_argument("--generations", type=int)
    parser.add_argument("--grid-step", type=float)
    args = parser.parse_args()
    designs = tuple(d.strip() for d in args.designs.split(",") if d.strip())
    unknown = set(designs) - set(DESIGNS)
    if unknown:
        parser.error(f"Unknown designs: {sorted(unknown)}")
    overrides = {k: v for k, v in {"seeds": args.seed, "generations": args.generations,
                                   "grid_step": args.grid_step}.items() if v}
    out = args.out or root / ("data/processed/2025/weight_optimization" if args.scope == "per-position"
                              else "data/processed/2025/weight_optimization_single")
    run(args.csv, out, designs, overrides, scope=args.scope)


if __name__ == "__main__":
    main()
