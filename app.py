import csv
import json
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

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
FIELD_LABELS = {
    "annual_income": "Annual income",
    "debt_to_income_ratio": "Debt-to-income ratio",
    "credit_score": "Credit score",
    "loan_amount": "Loan amount",
    "interest_rate": "Interest rate",
    "grade_subgrade": "Lender's grade",
    "marital_status": "Marital status",
    "education_level": "Education level",
    "employment_status": "Employment status",
    "loan_purpose": "Loan purpose",
}
MAX_ROWS = 10_000
MIN_CHECK_ROWS = 100
EXAMPLE_FILES = {"typical": "batch_typical.csv", "shifted": "batch_shifted.csv"}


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


class BatchRequest(BaseModel):
    applicants: list[dict] = Field(
        min_length=1,
        max_length=MAX_ROWS,
        description="One object per applicant with the same 10 fields as /predict. Other columns are ignored.",
    )


class BatchRow(BaseModel):
    row: int
    payback_probability: float | None = None
    decision: Literal["Approve", "Review", "Decline"] | None = None
    main_risk_factors: str = ""
    error: str | None = None


class DecisionCount(BaseModel):
    decision: Literal["Approve", "Review", "Decline"]
    count: int
    share_pct: float
    test_set_share_pct: float


class FieldCheck(BaseModel):
    field: str
    this_file: str
    training_data: str
    psi: float
    status: Literal["Stable", "Some shift", "Major shift"]


class DataCheck(BaseModel):
    status: Literal["Similar to training data", "Some shift", "Check before use", "Too few rows"]
    message: str
    what_to_do: str
    fields: list[FieldCheck]


class BatchResult(BaseModel):
    rows_received: int
    rows_scored: int
    rows_with_errors: int
    decisions: list[DecisionCount]
    data_check: DataCheck
    rows: list[BatchRow]


def show(name, value):
    if name in ("annual_income", "loan_amount"):
        return f"${value:,.0f}"
    if name == "interest_rate":
        return f"{value:.1f}%"
    if name == "debt_to_income_ratio":
        return f"{value:.2f}"
    if name == "credit_score":
        return f"{value:.0f}"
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


def contributions(rows):
    features = MODEL.named_steps["prep"].transform(rows)
    return MODEL.named_steps["model"].booster_.predict(features, pred_contrib=True)[:, :-1]


def top_factors(contrib, top=3):
    ranked = sorted(
        (pair for pair in zip(INPUT_COLUMNS, contrib) if pair[0] not in NOT_LISTED and pair[1] <= -MIN_IMPACT),
        key=lambda pair: pair[1],
    )
    return [name for name, _ in ranked[:top]]


def risk_factors(row, decision):
    factors = []
    for name in top_factors(contributions(row)[0]):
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


def validate(raw):
    data = {key: value.strip() if isinstance(value, str) else value for key, value in raw.items() if key in INPUT_COLUMNS}
    data = {key: value for key, value in data.items() if value not in ("", None)}
    try:
        return Applicant.model_validate(data).model_dump(), None
    except ValidationError as error:
        problems = []
        for item in error.errors():
            name = item["loc"][0] if item["loc"] else "row"
            message = "missing" if item["type"] == "missing" else item["msg"].replace("Input should be", "must be")
            problems.append(f"{FIELD_LABELS.get(name, name)}: {message}")
        return None, "; ".join(problems)


def psi(actual_pct, expected_pct):
    actual = np.maximum(np.asarray(actual_pct, dtype=float) / 100, 1e-4)
    expected = np.maximum(np.asarray(expected_pct, dtype=float) / 100, 1e-4)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def shift_status(value):
    if value >= 0.25:
        return "Major shift"
    if value >= 0.10:
        return "Some shift"
    return "Stable"


def check_field(name, values):
    if name in REFERENCE["decile_share_pct"]:
        edges = REFERENCE["percentiles"][name][10:91:10]
        counts = np.bincount(np.searchsorted(edges, values.to_numpy(dtype=float), side="right"), minlength=10)
        value = psi(counts / len(values) * 100, REFERENCE["decile_share_pct"][name])
        this_file = f"Median {show(name, float(values.median()))}"
        training = f"Median {show(name, REFERENCE['percentiles'][name][50])}"
    else:
        expected = pd.Series(REFERENCE["share_pct_by_level"][name])
        actual = values.value_counts(normalize=True).mul(100).reindex(expected.index, fill_value=0)
        value = psi(actual.to_numpy(), expected.to_numpy())
        level = (actual - expected).abs().idxmax()
        this_file = f"{level}: {actual[level]:.1f}%"
        training = f"{level}: {expected[level]:.1f}%"
    return FieldCheck(
        field=FIELD_LABELS[name], this_file=this_file, training_data=training, psi=round(value, 3), status=shift_status(value)
    )


def data_check(frame):
    if len(frame) < MIN_CHECK_ROWS:
        return DataCheck(
            status="Too few rows",
            message=f"The data check needs at least {MIN_CHECK_ROWS} scored rows; this file has {len(frame)}.",
            what_to_do="Use the decisions as usual; to check the data, score a file with more rows.",
            fields=[],
        )
    fields = [check_field(name, frame[name]) for name in INPUT_COLUMNS]
    major = [f.field for f in fields if f.status == "Major shift"]
    some = [f.field for f in fields if f.status == "Some shift"]
    if major:
        return DataCheck(
            status="Check before use",
            message=(
                f"These applicants differ a lot from the loans the model learned from ({', '.join(major)}). "
                "The scores are less reliable, and the test-set default rates for each tier may not apply."
            ),
            what_to_do=(
                "Use the scores only to rank applicants, and do not rely on the tier default rates "
                "until the model is re-checked on recent loans."
            ),
            fields=fields,
        )
    if some:
        return DataCheck(
            status="Some shift",
            message=f"Mostly similar to the loans the model learned from. Watch: {', '.join(some)}.",
            what_to_do="Use the decisions, and watch these fields in the next files.",
            fields=fields,
        )
    return DataCheck(
        status="Similar to training data",
        message="These applicants look like the loans the model learned from, so the scores and tier default rates should apply.",
        what_to_do="Use the decisions as usual.",
        fields=fields,
    )


app = FastAPI(
    title="Loan Payback Scoring API",
    description=(
        "Scores loan applicants with the project's LightGBM model (test ROC AUC 0.921). "
        "/predict scores one applicant: payback probability, an Approve / Review / Decline decision "
        "(cutoffs 0.89 and 0.77), and the main risk factors with what a loan officer should check. "
        "/predict/batch scores up to 10,000 applicants and checks whether they look like the training data "
        "(population stability index by field). For the point-and-click page, open the home page (/)."
    ),
    version="1.1",
)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/examples", include_in_schema=False)
def examples():
    with open(ROOT / "examples" / "example_applicants.csv", newline="") as file:
        return list(csv.DictReader(file))


@app.get("/examples/batch/{name}", include_in_schema=False)
def example_file(name: Literal["typical", "shifted"]):
    return FileResponse(ROOT / "examples" / EXAMPLE_FILES[name], media_type="text/csv", filename=EXAMPLE_FILES[name])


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


@app.post("/predict/batch", response_model=BatchResult, tags=["Scoring"], summary="Score many applicants and check the data")
def predict_batch(request: BatchRequest):
    checked = [validate(raw) for raw in request.applicants]
    rows = [BatchRow(row=i + 1, error=error) for i, (_, error) in enumerate(checked)]
    valid = [i for i, (data, _) in enumerate(checked) if data]
    frame = pd.DataFrame([checked[i][0] for i in valid], columns=INPUT_COLUMNS)
    counts = dict.fromkeys(TIERS, 0)
    if valid:
        probs = MODEL.predict_proba(frame)[:, 1]
        flagged = np.flatnonzero(probs < CUTOFFS["approve_at_or_above"])
        contrib = dict(zip(flagged, contributions(frame.iloc[flagged]))) if len(flagged) else {}
        for k, (i, prob, record) in enumerate(zip(valid, probs, frame.to_dict("records"))):
            decision = decide(prob)
            counts[decision] += 1
            names = top_factors(contrib[k]) if k in contrib else []
            rows[i] = BatchRow(
                row=i + 1,
                payback_probability=round(float(prob), 3),
                decision=decision,
                main_risk_factors="; ".join(f"{FIELD_LABELS[n]}: {show(n, record[n])}" for n in names),
            )
    scored = len(valid)
    decisions = [
        DecisionCount(
            decision=name,
            count=count,
            share_pct=round(count / scored * 100, 1) if scored else 0.0,
            test_set_share_pct=TIERS[name]["share_of_loans"],
        )
        for name, count in counts.items()
    ]
    return BatchResult(
        rows_received=len(rows),
        rows_scored=scored,
        rows_with_errors=len(rows) - scored,
        decisions=decisions,
        data_check=data_check(frame),
        rows=rows,
    )


@app.get("/health", tags=["System"], summary="Check that the model is loaded")
def health():
    return {
        "status": "ready",
        "model": METADATA["model"],
        "test_roc_auc": METADATA["test_roc_auc"],
        "tier_cutoffs": CUTOFFS,
    }
