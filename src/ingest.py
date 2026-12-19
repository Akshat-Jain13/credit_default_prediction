"""Load synthetic or LendingClub accepted-loan source data."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.generate_data import generate_dataset


def load_data(source: str = "synthetic", input_path: str | Path | None = None,
              output_path: str | Path = "data/raw/loans.csv", rows: int = 50_000,
              seed: int = 42) -> pd.DataFrame:
    """Load a local Kaggle CSV or create synthetic data and save a raw copy."""
    if source == "synthetic":
        frame = generate_dataset(n_rows=rows, seed=seed)
    elif source == "kaggle":
        if input_path is None:
            raise ValueError("--input is required when --source kaggle is selected")
        path = Path(input_path)
        if not path.is_file():
            raise FileNotFoundError(f"LendingClub CSV not found: {path}")
        # low_memory=False keeps mixed Kaggle columns from being inconsistently typed.
        frame = pd.read_csv(path, low_memory=False)
    else:
        raise ValueError("source must be either 'synthetic' or 'kaggle'")

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["synthetic", "kaggle"], default="synthetic")
    parser.add_argument("--input", type=Path, help="Path to accepted_2007_to_2018Q4.csv")
    parser.add_argument("--output", type=Path, default=Path("data/raw/loans.csv"))
    parser.add_argument("--rows", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    frame = load_data(args.source, args.input, args.output, args.rows, args.seed)
    print(f"Loaded {len(frame):,} rows and {len(frame.columns):,} columns into {args.output}")


if __name__ == "__main__":
    main()
