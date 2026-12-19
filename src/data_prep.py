"""Clean loan records, define the default target, and split by issue vintage."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


STATUS_MAP = {
    "Fully Paid": 0,
    "Charged Off": 1,
    "Default": 1,
    "Does not meet the credit policy. Status:Fully Paid": 0,
    "Does not meet the credit policy. Status:Charged Off": 1,
}


def _normalize_issue_dates(frame: pd.DataFrame) -> pd.Series:
    """Parse both Kaggle's abbreviated month-year and ISO synthetic dates."""
    dates = pd.to_datetime(frame["issue_d"], errors="coerce", format="mixed")
    # Pandas versions before format='mixed' may not parse all mixed formats.
    missing = dates.isna()
    if missing.any():
        dates.loc[missing] = pd.to_datetime(frame.loc[missing, "issue_d"], errors="coerce")
    return dates.dt.to_period("M").dt.to_timestamp()


def prepare_data(frame: pd.DataFrame, train_end: str = "2016-12-31",
                 validation_end: str = "2017-12-31",
                 oot_end: str = "2018-12-31") -> dict[str, pd.DataFrame]:
    """Return cleaned train, validation and OOT DataFrames.

    Only loans with a clearly observed terminal performance status are retained.
    Chronological boundaries are inclusive; rows outside the specified window
    are excluded. Feature fitting belongs downstream and must use train only.
    """
    required = {"issue_d", "loan_status"}
    missing_columns = required.difference(frame.columns)
    if missing_columns:
        raise ValueError(f"Input is missing required columns: {sorted(missing_columns)}")
    clean = frame.copy()
    clean["issue_d"] = _normalize_issue_dates(clean)
    clean["target"] = clean["loan_status"].astype("string").str.strip().map(STATUS_MAP)
    clean = clean.dropna(subset=["issue_d", "target"])
    clean["target"] = clean["target"].astype("int8")
    clean = clean.loc[clean["issue_d"] <= pd.Timestamp(oot_end)].copy()
    train_cut = pd.Timestamp(train_end)
    validation_cut = pd.Timestamp(validation_end)
    if train_cut >= validation_cut:
        raise ValueError("train_end must be earlier than validation_end")
    if validation_cut >= pd.Timestamp(oot_end):
        raise ValueError("validation_end must be earlier than oot_end")

    splits = {
        "train": clean.loc[clean["issue_d"] <= train_cut].copy(),
        "validation": clean.loc[(clean["issue_d"] > train_cut) & (clean["issue_d"] <= validation_cut)].copy(),
        "oot": clean.loc[(clean["issue_d"] > validation_cut) & (clean["issue_d"] <= pd.Timestamp(oot_end))].copy(),
    }
    empty = [name for name, part in splits.items() if part.empty]
    if empty:
        raise ValueError(f"Empty split(s): {empty}; check issue dates and split boundaries")
    for name, part in splits.items():
        if part["target"].nunique() < 2:
            raise ValueError(f"Split '{name}' contains only one target class")
    if not (splits["train"]["issue_d"].max() < splits["validation"]["issue_d"].min()
            and splits["validation"]["issue_d"].max() < splits["oot"]["issue_d"].min()):
        raise RuntimeError("Chronological split invariant failed")
    return splits


def save_splits(splits: dict[str, pd.DataFrame], output_dir: str | Path = "data/processed") -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in splits.items():
        frame.to_csv(output / f"{name}.csv", index=False)
        print(f"{name:10s} {len(frame):>7,} rows | {frame['issue_d'].min():%Y-%m} to {frame['issue_d'].max():%Y-%m} | bad rate {frame['target'].mean():.2%}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/loans.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--train-end", default="2016-12-31")
    parser.add_argument("--validation-end", default="2017-12-31")
    parser.add_argument("--oot-end", default="2018-12-31")
    args = parser.parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(f"Raw input not found: {args.input}. Run src/ingest.py first.")
    data = pd.read_csv(args.input, low_memory=False)
    splits = prepare_data(data, args.train_end, args.validation_end, args.oot_end)
    save_splits(splits, args.output_dir)


if __name__ == "__main__":
    main()
