"""Run: python -m statistics_module.auto_encoder --experiment all"""

import argparse
from pathlib import Path

if __package__:
    from .train import run_experiment
else:
    # Direct execution does not establish a package for relative imports.
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from statistics_module.auto_encoder.train import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 2025 player autoencoders (AE1-AE3 outfield, AE3b goalkeepers)")
    default = Path(__file__).resolve().parents[3] / "data/processed/2025/player_trait_profiles.csv"
    parser.add_argument("--source", type=Path, default=default)
    parser.add_argument("--output-directory", type=Path, default=None)
    parser.add_argument("--experiment", choices=("ae0a", "ae0b", "ae1", "ae2", "ae3", "ae3b", "both", "all"), default="all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--embedding-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--league-one-hot", action="store_true", help="Add training-team domestic-league one-hot inputs and reconstruction")
    parser.add_argument("--league-weight", type=float, default=0.25, help="Weight of league reconstruction block (default: 0.25)")
    parser.add_argument("--name", help="Unique output name (only with one experiment)")
    args = parser.parse_args()
    if args.name and args.experiment in {"both", "all"}:
        parser.error("--name requires a single --experiment")
    if args.league_one_hot and args.experiment == "ae3b":
        parser.error("--league-one-hot is not supported for the goalkeeper AE3b")
    selected = ("ae1", "ae2", "ae3") if args.experiment == "all" else (
        ("ae1", "ae2") if args.experiment == "both" else (args.experiment,)
    )
    for experiment in selected:
        result = run_experiment(
            args.source, experiment, output_directory=args.output_directory,
            seed=args.seed, epochs=args.epochs, patience=args.patience,
            batch_size=args.batch_size, embedding_size=args.embedding_size,
            learning_rate=args.learning_rate, name=args.name,
            league_one_hot=args.league_one_hot, league_weight=args.league_weight,
        )
        print(f"{experiment}: {result}")


if __name__ == "__main__":
    main()
