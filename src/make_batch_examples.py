import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = json.loads((ROOT / "artifacts" / "reference_stats.json").read_text())
OUT_DIR = ROOT / "examples"
ROWS = 1000


def numbers(rng, col, low, high):
    return np.interp(rng.uniform(low, high, ROWS), np.arange(101), REFERENCE["percentiles"][col])


def levels(rng, col, shares=None):
    shares = shares or REFERENCE["share_pct_by_level"][col]
    weights = np.array(list(shares.values()), dtype=float)
    return rng.choice(list(shares), ROWS, p=weights / weights.sum())


def grades(rng, credit_score):
    shares = REFERENCE["share_pct_by_level"]["grade_subgrade"]
    order = sorted(shares)
    cumulative = np.cumsum([shares[g] for g in order]) / sum(shares.values())
    rank = pd.Series(credit_score + rng.normal(0, 15, ROWS)).rank(ascending=False, pct=True).to_numpy()
    return [order[min(int(np.searchsorted(cumulative, r)), len(order) - 1)] for r in rank]


def batch(seed, shifted):
    rng = np.random.default_rng(seed)
    employment = dict(REFERENCE["share_pct_by_level"]["employment_status"])
    if shifted:
        employment = {"Employed": 55.0, "Self-employed": 7.0, "Retired": 2.0, "Student": 6.0, "Unemployed": 30.0}
    df = pd.DataFrame({"application_id": [f"{'S' if shifted else 'T'}{i:04d}" for i in range(1, ROWS + 1)]})
    df["annual_income"] = numbers(rng, "annual_income", 0, 60 if shifted else 100).round(-2).astype(int)
    df["debt_to_income_ratio"] = numbers(rng, "debt_to_income_ratio", 40 if shifted else 0, 100).round(3)
    df["credit_score"] = numbers(rng, "credit_score", 0, 100).round().astype(int)
    df["loan_amount"] = numbers(rng, "loan_amount", 0, 100).round(-2).astype(int)
    df["interest_rate"] = numbers(rng, "interest_rate", 0, 100).round(2)
    df["grade_subgrade"] = grades(rng, df["credit_score"].to_numpy())
    df["marital_status"] = levels(rng, "marital_status")
    df["education_level"] = levels(rng, "education_level")
    df["employment_status"] = levels(rng, "employment_status", employment)
    df["loan_purpose"] = levels(rng, "loan_purpose")
    return df


def main():
    batch(1, False).to_csv(OUT_DIR / "batch_typical.csv", index=False)
    batch(2, True).to_csv(OUT_DIR / "batch_shifted.csv", index=False)
    print(f"Wrote {ROWS:,} invented applicants to examples/batch_typical.csv and examples/batch_shifted.csv")


if __name__ == "__main__":
    main()
