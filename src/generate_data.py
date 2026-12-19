"""Generate a reproducible LendingClub-style loan performance dataset."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate_dataset(n_rows: int = 50_000, seed: int = 42) -> pd.DataFrame:
    """Return synthetic applications issued between 2016 and 2018.

    The target is generated from application-time risk characteristics. The
    resulting ``loan_status`` is an outcome label and must never be a feature.
    """
    if n_rows < 3:
        raise ValueError("n_rows must be at least 3 to cover all three years")
    rng = np.random.default_rng(seed)

    issue_dates = pd.to_datetime(
        rng.integers(pd.Timestamp("2016-01-01").value // 10**9,
                     pd.Timestamp("2019-01-01").value // 10**9,
                     size=n_rows), unit="s"
    ).normalize()
    annual_income = np.clip(rng.lognormal(np.log(72_000), 0.55, n_rows), 18_000, 400_000)
    loan_amnt = np.clip(rng.choice([1, 2, 3, 4, 5], n_rows, p=[.08, .20, .34, .25, .13]) * 5_000
                        + rng.normal(0, 1_800, n_rows), 1_000, 40_000)
    grade = rng.choice(list("ABCDEFG"), n_rows, p=[.20, .28, .23, .15, .08, .04, .02])
    grade_risk = pd.Series(grade).map(dict(zip("ABCDEFG", [.0, .22, .48, .78, 1.08, 1.42, 1.8]))).to_numpy()
    dti = np.clip(rng.gamma(3.0, 5.0, n_rows), 0, 55)
    delinq_2yrs = np.clip(rng.poisson(.22 + .28 * grade_risk), 0, 8)
    inquiries_6m = np.clip(rng.poisson(.55 + .42 * grade_risk), 0, 8)
    open_acc = np.clip(rng.poisson(8, n_rows) + 1, 1, 35)
    revol_util = np.clip(rng.beta(2.1 + grade_risk, 2.5, n_rows) * 115, 0, 150)
    term = rng.choice([36, 60], n_rows, p=[.72, .28])
    int_rate = np.clip(7.0 + grade_risk * 3.1 + rng.normal(0, 1.2, n_rows), 5.3, 30.0)
    installment = loan_amnt * (int_rate / 1200) / (1 - (1 + int_rate / 1200) ** (-term))
    emp_length = rng.choice([0, 1, 2, 3, 5, 10], n_rows, p=[.08, .10, .12, .14, .25, .31])
    home_ownership = rng.choice(["RENT", "MORTGAGE", "OWN", "OTHER"], n_rows, p=[.42, .46, .11, .01])
    purpose = rng.choice(["debt_consolidation", "credit_card", "home_improvement", "major_purchase", "other"],
                         n_rows, p=[.55, .20, .09, .06, .10])

    # Later vintages receive a mild macro risk adjustment; labels are simulated outcomes.
    year_shift = pd.Series(issue_dates.year).map({2016: .0, 2017: -.08, 2018: .12}).to_numpy()
    logit = (-2.75 + .046 * (dti - 15) + .035 * (int_rate - 12)
             + .31 * delinq_2yrs + .16 * inquiries_6m + .012 * (revol_util - 55)
             + .31 * (term == 60) + .12 * (emp_length == 0) + year_shift)
    probability = 1 / (1 + np.exp(-logit))
    charged_off = rng.binomial(1, probability)
    loan_status = np.where(charged_off == 1, "Charged Off", "Fully Paid")

    return pd.DataFrame({
        "loan_id": [f"SYN{i:07d}" for i in range(n_rows)],
        "issue_d": issue_dates.strftime("%Y-%m-%d"),
        "loan_amnt": loan_amnt.round(2), "funded_amnt": loan_amnt.round(2),
        "annual_inc": annual_income.round(2), "dti": dti.round(3),
        "int_rate": int_rate.round(3), "installment": installment.round(2),
        "term": pd.Series(term).astype(str) + " months", "grade": grade,
        "emp_length": emp_length, "home_ownership": home_ownership,
        "purpose": purpose, "revol_util": revol_util.round(3),
        "inq_last_6mths": inquiries_6m, "delinq_2yrs": delinq_2yrs,
        "open_acc": open_acc, "total_acc": np.clip(open_acc + rng.poisson(10, n_rows), 1, 80),
        "loan_status": loan_status,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("data/raw/synthetic_lendingclub.csv"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame = generate_dataset(args.rows, args.seed)
    frame.to_csv(args.output, index=False)
    rate = frame["loan_status"].eq("Charged Off").mean()
    print(f"Wrote {len(frame):,} rows to {args.output} (charged-off rate: {rate:.1%})")


if __name__ == "__main__":
    main()
