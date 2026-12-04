import csv
import json
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parent
MODEL = joblib.load(ROOT / "artifacts" / "model.joblib")
METADATA = json.loads((ROOT / "artifacts" / "model_metadata.json").read_text())
CUTOFFS = METADATA["tier_cutoffs"]
INPUT_COLUMNS = METADATA["input_columns"]
REFERENCE = json.loads((ROOT / "artifacts" / "reference_stats.json").read_text())

GRADES = Literal[
    "A1", "A2", "A3", "A4", "A5", "B1", "B2", "B3", "B4", "B5",
    "C1", "C2", "C3", "C4", "C5", "D1", "D2", "D3", "D4", "D5",
    "E1", "E2", "E3", "E4", "E5", "F1", "F2", "F3", "F4", "F5",
]

TIERS = {
    "Approve": {
        "risk": "Low risk",
        "next_step": "Approve the loan.",
        "share_of_loans": 61.7,
        "default_rate": 3.7,
    },
    "Review": {
        "risk": "Medium risk",
        "next_step": "Send to a loan officer. Check the risk factors below before deciding.",
        "share_of_loans": 15.0,
        "default_rate": 15.3,
    },
    "Decline": {
        "risk": "High risk",
        "next_step": "Decline the loan. After verifying the application, give the applicant the specific reasons in the decline notice.",
        "share_of_loans": 23.3,
        "default_rate": 66.8,
    },
}

NOT_LISTED = {"interest_rate", "grade_subgrade", "marital_status"}
MIN_IMPACT = 0.2
CREDIT_NOTE = (
    "Officer to complete: take the reason from the key factors on the credit bureau report, for example "
    "\"Delinquent past or present credit obligations with others\" or \"Limited credit experience\". "
    "A low score alone is not a specific reason."
)
INCOME_REASON = "Income insufficient for amount of credit requested"

FACTORS = {
    "annual_income": ("Annual income", "Verify income with pay stubs, tax returns, or benefit statements.", INCOME_REASON),
    "debt_to_income_ratio": ("Debt-to-income ratio", "Verify current debts on the credit report and monthly income.", "Excessive obligations in relation to income"),
    "credit_score": ("Credit score", "Review the credit report for late or missed payments.", None),
    "loan_amount": ("Loan amount", "Consider offering a smaller loan.", INCOME_REASON),
    "employment_status": ("Employment status", "Confirm a stable source of income before lending.", INCOME_REASON),
    "education_level": ("Education level", "Minor factor; confirm the application details.", None),
    "loan_purpose": ("Loan purpose", "Minor factor; confirm what the loan will be used for.", None),
}
HIGHER_IS_RISKIER = {"debt_to_income_ratio", "loan_amount"}


class Applicant(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [{
                "annual_income": 45000,
                "debt_to_income_ratio": 0.12,
                "credit_score": 680,
                "loan_amount": 15000,
                "interest_rate": 12.4,
                "grade_subgrade": "C3",
                "marital_status": "Single",
                "education_level": "Bachelor's",
                "employment_status": "Employed",
                "loan_purpose": "Debt consolidation",
            }]
        },
    )

    annual_income: float = Field(gt=0, le=10_000_000, description="Yearly income in dollars, e.g. 45000")
    debt_to_income_ratio: float = Field(gt=0, le=5, description="Monthly debt payments / monthly income, e.g. 0.12")
    credit_score: int = Field(ge=300, le=850, description="Credit bureau score, 300 to 850")
    loan_amount: float = Field(gt=0, le=10_000_000, description="Requested loan amount in dollars")
    interest_rate: float = Field(gt=0, le=100, description="Annual interest rate in percent, e.g. 12.4")
    grade_subgrade: GRADES = Field(description="Lender's own grade, A1 (best) to F5 (worst)")
    marital_status: Literal["Single", "Married", "Divorced", "Widowed"]
    education_level: Literal["High School", "Bachelor's", "Master's", "PhD", "Other"]
    employment_status: Literal["Employed", "Self-employed", "Retired", "Student", "Unemployed"]
    loan_purpose: Literal["Business", "Car", "Debt consolidation", "Education", "Home", "Medical", "Vacation", "Other"]


class RiskFactor(BaseModel):
    factor: str
    value: str
    compared_with_others: str
    what_to_check: str
    reason_for_applicant: str | None = None
    reason_note: str | None = None


class Decision(BaseModel):
    payback_probability: float
    decision: Literal["Approve", "Review", "Decline"]
    risk_level: str
    next_step: str
    tier_default_rate_on_test_set: float
    tier_share_of_test_loans: float
    main_risk_factors: list[RiskFactor]


def show(name, value):
    if name in ("annual_income", "loan_amount"):
        return f"${value:,.0f}"
    if name == "interest_rate":
        return f"{value:.1f}%"
    if name == "debt_to_income_ratio":
        return f"{value:.2f}"
    return str(value)


def decide(prob):
    if prob >= CUTOFFS["approve_at_or_above"]:
        return "Approve"
    if prob >= CUTOFFS["decline_below"]:
        return "Review"
    return "Decline"


def compare(name, value):
    if name in REFERENCE["percentiles"]:
        pct = int(np.searchsorted(REFERENCE["percentiles"][name], value, side="left"))
        if name in HIGHER_IS_RISKIER:
            return f"Higher than {min(max(pct - 1, 0), 99)}% of applicants"
        return f"Lower than {min(max(100 - pct, 0), 99)}% of applicants"
    rate = REFERENCE["payback_pct_by_level"][name][value]
    return f"{value} borrowers repaid {rate}% of loans (all borrowers: {REFERENCE['overall_payback_pct']}%)"


def risk_factors(row, decision, top=3):
    features = MODEL.named_steps["prep"].transform(row)
    contrib = MODEL.named_steps["model"].booster_.predict(features, pred_contrib=True)[0][:-1]
    ranked = sorted(
        (pair for pair in zip(INPUT_COLUMNS, contrib) if pair[0] not in NOT_LISTED and pair[1] <= -MIN_IMPACT),
        key=lambda pair: pair[1],
    )
    factors = []
    for name, _ in ranked[:top]:
        label, check, reason = FACTORS[name]
        value = row.iloc[0][name]
        factors.append(RiskFactor(
            factor=label,
            value=show(name, value),
            compared_with_others=compare(name, value),
            what_to_check=check,
            reason_for_applicant=reason if decision == "Decline" else None,
            reason_note=CREDIT_NOTE if decision == "Decline" and name == "credit_score" else None,
        ))
    return factors


app = FastAPI(
    title="Loan Payback Scoring API",
    description=(
        "Scores one loan applicant with the project's LightGBM model (test ROC AUC 0.921). "
        "Returns the payback probability, an Approve / Review / Decline decision "
        "(cutoffs 0.89 and 0.77), and the main risk factors with what a loan officer should check. "
        "For the point-and-click page, open the home page (/)."
    ),
    version="1.0",
)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/examples", include_in_schema=False)
def examples():
    with open(ROOT / "examples" / "example_applicants.csv", newline="") as file:
        return list(csv.DictReader(file))


@app.post("/predict", response_model=Decision, tags=["Scoring"], summary="Score one loan applicant")
def predict(applicant: Applicant):
    row = pd.DataFrame([applicant.model_dump()])[INPUT_COLUMNS]
    prob = float(MODEL.predict_proba(row)[0, 1])
    decision = decide(prob)
    tier = TIERS[decision]
    return Decision(
        payback_probability=round(prob, 3),
        decision=decision,
        risk_level=tier["risk"],
        next_step=tier["next_step"],
        tier_default_rate_on_test_set=tier["default_rate"],
        tier_share_of_test_loans=tier["share_of_loans"],
        main_risk_factors=[] if decision == "Approve" else risk_factors(row, decision),
    )


@app.get("/health", tags=["System"], summary="Check that the model is loaded")
def health():
    return {
        "status": "ready",
        "model": METADATA["model"],
        "test_roc_auc": METADATA["test_roc_auc"],
        "tier_cutoffs": CUTOFFS,
    }
