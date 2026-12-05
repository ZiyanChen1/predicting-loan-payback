import csv
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
NUMBERS = ["annual_income", "debt_to_income_ratio", "credit_score", "loan_amount", "interest_rate"]


def call(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(BASE_URL + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def expected_decision(prob, cutoffs):
    if prob >= cutoffs["approve_at_or_above"]:
        return "Approve"
    if prob >= cutoffs["decline_below"]:
        return "Review"
    return "Decline"


def main():
    metadata = json.loads((ROOT / "artifacts" / "model_metadata.json").read_text())
    cutoffs = metadata["tier_cutoffs"]

    try:
        status, body = call("/health")
    except urllib.error.URLError:
        sys.exit(f"Cannot reach the API at {BASE_URL}. Start it first (uvicorn or docker run), then run this check again.")
    assert status == 200 and body["status"] == "ready", "API is not ready"
    print(f"Health: {body['status']} (test ROC AUC {body['test_roc_auc']})")

    with open(ROOT / "examples" / "example_applicants.csv", newline="") as file:
        applicants = list(csv.DictReader(file))

    for row in applicants:
        name = row.pop("applicant")
        for col in NUMBERS:
            row[col] = float(row[col])
        row["credit_score"] = int(row["credit_score"])
        status, body = call("/predict", row)
        reference = metadata["reference_predictions"][name]
        assert status == 200, f"applicant {name}: status {status}"
        assert abs(body["payback_probability"] - round(reference, 3)) < 1e-9, f"applicant {name}: probability differs"
        assert body["decision"] == expected_decision(reference, cutoffs), f"applicant {name}: wrong decision"
        reasons = "; ".join(f"{f['factor']}: {f['value']}" for f in body["main_risk_factors"]) or "none"
        print(f"Applicant {name}: {body['payback_probability']:.3f} -> {body['decision']} | risk factors: {reasons}")

    status, body = call("/predict/batch", {"applicants": applicants})
    assert status == 200 and body["rows_scored"] == len(applicants), "batch scoring failed"
    for row, scored in zip(applicants, body["rows"]):
        single = call("/predict", row)[1]
        assert scored["payback_probability"] == single["payback_probability"], "batch and single scores differ"
        assert scored["decision"] == single["decision"], "batch and single decisions differ"
    print(f"Batch of {len(applicants)} examples: same scores and decisions as one at a time")

    expected_checks = {"typical": "Similar to training data", "shifted": "Check before use"}
    for name, expected in expected_checks.items():
        with open(ROOT / "examples" / f"batch_{name}.csv", newline="") as file:
            rows = list(csv.DictReader(file))
        status, body = call("/predict/batch", {"applicants": rows})
        assert status == 200 and body["rows_scored"] == len(rows), f"{name} file: scoring failed"
        check = body["data_check"]
        assert check["status"] == expected, f"{name} file: data check says {check['status']}"
        mix = ", ".join(f"{d['decision']} {d['share_pct']}%" for d in body["decisions"])
        shifted = ", ".join(f["field"] for f in check["fields"] if f["status"] == "Major shift") or "none"
        print(f"File batch_{name}.csv: {body['rows_scored']} rows scored ({mix}) | data check: {check['status']} | major shift: {shifted}")

    valid = applicants[1]
    bad_inputs = {
        "credit score 900": {**valid, "credit_score": 900},
        "unknown employment status": {**valid, "employment_status": "Jobless"},
        "missing loan amount": {k: v for k, v in valid.items() if k != "loan_amount"},
    }
    for label, body in bad_inputs.items():
        status, response = call("/predict", body)
        assert status == 422, f"{label}: expected 422, got {status}"
        field = response["detail"][0]["loc"][-1]
        print(f"Invalid input rejected ({label}): 422, field '{field}'")

    with urllib.request.urlopen(BASE_URL + "/") as response:
        assert response.status == 200 and b"Loan Application Scoring" in response.read(), "home page is not available"
    print(f"Home page: available at {BASE_URL}/")

    print("All API checks passed.")


if __name__ == "__main__":
    main()
