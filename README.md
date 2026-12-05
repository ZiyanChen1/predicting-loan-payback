# Predicting Loan Payback

Data: Kaggle Playground Series S5E11, [Predicting Loan Payback](https://www.kaggle.com/competitions/playground-series-s5e11)

## Overview
This project asks whether a machine learning model can rank borrowers by default risk better than the lender's own grade, so a lender can approve more loans without higher default losses. It compares three baselines (always "repaid", the lender's grade, and a credit score + debt-to-income scorecard) with logistic regression and LightGBM. On a held-out test set, LightGBM reaches a ROC AUC of 0.921, versus 0.658 for the lender's grade, and at the same default losses it approves 93.4% of loans instead of 80%.

**To read the analysis without installing anything,** open [`01_eda.ipynb`](01_eda.ipynb) and [`02_modeling.ipynb`](02_modeling.ipynb) on this page; GitHub shows all saved outputs. The steps below are only for rerunning the project.

## Repository structure
```
predicting-loan-payback/
├── README.md
├── requirements.txt          pinned packages for the analysis, the scoring app and the Docker image
├── .gitignore               
├── app.py                    FastAPI app: scoring page (/) and API (/predict, /predict/batch, /health)
├── static/
│   └── index.html            the loan officer's scoring page
├── Dockerfile                builds the scoring service into a Docker image
├── .dockerignore
├── 01_eda.ipynb              data audit and exploratory analysis, with interpretations
├── 02_modeling.ipynb         60/20/20 split, baselines, models, test-set checks, business impact, risk tiers
├── src/
│   ├── eda_audit.py          reproducible audit and cleaning pipeline
│   ├── train.py              trains the final model and saves it to artifacts/
│   └── make_batch_examples.py  writes the two invented example files for file scoring
├── tests/
│   ├── test_model.py         reloads the saved model and checks its predictions
│   └── check_api.py          tests the running API (single and file scoring, data check, invalid requests)
├── artifacts/
│   ├── model.joblib          saved model: encoding + LightGBM in one pipeline
│   ├── model_metadata.json   input columns, output meaning, tier cutoffs, versions, reference predictions
│   └── reference_stats.json  aggregate statistics of the training set for comparisons and the data check (no rows)
├── examples/
│   ├── example_applicants.csv  five invented applicants for testing (not Kaggle data)
│   ├── batch_typical.csv       1,000 invented applicants that look like the training data
│   └── batch_shifted.csv       1,000 invented applicants with more unemployed, lower-income, higher-debt borrowers
├── data/
│   └── download_data.py      downloads the Kaggle data with your own account (data files are not tracked)
└── reports/                  figures and result tables used in the paper and slides
```

## How to reproduce

### 1. Set up the environment
Python 3.11 or later.

**Windows (PowerShell)**
```
git clone https://github.com/ZiyanChen1/predicting-loan-payback.git
cd predicting-loan-payback
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
If PowerShell says "running scripts is disabled on this system", run this once, then activate again:
```
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

**Mac (Terminal)**
```
git clone https://github.com/ZiyanChen1/predicting-loan-payback.git
cd predicting-loan-payback
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Download the data (not included)
The Kaggle competition rules do not allow sharing the competition data, so **no data files are stored in this repository**. Each user downloads them with their own Kaggle account:

1. Sign in to Kaggle and accept the competition rules: https://www.kaggle.com/competitions/playground-series-s5e11/rules
2. Log in to the Kaggle API (one time; opens a browser):
   ```
   kaggle auth login
   ```
3. Download the files into `data/`:
   ```
   python data/download_data.py
   ```

### 3. Run the project
With the environment active, type the commands below **in this order** in any terminal opened in the project folder (PowerShell, Mac Terminal, or the terminal inside VS Code). Each part uses the files written by the part before it. All results are saved to files, so no browser or VS Code window is needed.

#### 3.1 Data audit script: `src/eda_audit.py`
```
python src/eda_audit.py
```
Expected results:
- A printed audit summary: 593,994 training rows and 254,569 test rows; 0 missing values, duplicates, boundary violations and category issues.
- Outlier and skewness tables, and one highly correlated pair (credit score vs. grade, r = −0.91).
- Two EDA charts in `reports/` (payback by DTI decile and by category), and `train_clean.csv` / `test_clean.csv` in `data/`.

#### 3.2 EDA notebook: `01_eda.ipynb`
```
jupyter nbconvert --to notebook --execute --inplace 01_eda.ipynb
```
This runs every cell and saves the results inside the notebook.

Expected results (the notebook should finish without errors):
- Data shape, column types, and the target cast from float to integer
- Missing-value, duplicate, boundary and category checks
- Outliers (Tukey 1.5 × IQR) with box plots
- Skewness before and after the log transform
- Correlation heatmap
- Charts: target split, payback by employment status, by debt-to-income decile and by grade
- Business data dictionary (`reports/data_dictionary.csv`) and a check of the cleaned columns

#### 3.3 Modeling notebook: `02_modeling.ipynb`
It takes several minutes.
```
jupyter nbconvert --to notebook --execute --inplace 02_modeling.ipynb
```
Expected results:

| Output | File | What to check |
|---|---|---|
| Model results (5-fold CV and test set) | `reports/test_results.csv`, `reports/roc_curve_test.png` | LightGBM test ROC AUC ≈ 0.921 vs. 0.658 (lender's grade) |
| Risk drivers | `reports/lgbm_feature_importance.png` | Top three: employment status, debt-to-income, credit score |
| Confusion matrix and calibration | `reports/confusion_matrix_test.png`, `reports/calibration_test.png` | Recall (not repaid) 60.8%; probabilities within 1 point of actual payback |
| Fairness by gender | `reports/fairness_gender.csv` | Female vs. male ROC AUC 0.922 vs. 0.920 |
| Business impact | `reports/business_impact.png` | ≈ $97.2M (LightGBM) vs. $242.0M (lender's grade) at 80% kept |
| Same losses, more lending | `reports/same_loss_more_lending.csv` | LightGBM approves 93.4% vs. 80.0% at $242.0M defaulted principal |
| Risk tiers | `reports/risk_tiers.csv`, `reports/tier_sensitivity.csv` | Default rates 3.7% / 15.3% / 66.8% on the test set; all nine scenarios positive |

#### 3.4 Saved model: `src/train.py` and `tests/test_model.py`
```
python src/train.py
python tests/test_model.py
```
`train.py` trains the final LightGBM model on the same 60% training set as the notebook and saves it to `artifacts/model.joblib` (about 10 seconds). `test_model.py` reloads that file in a fresh run and scores the five invented applicants in `examples/example_applicants.csv`.

Expected results:
- `train.py` prints `Test ROC AUC: 0.9207`, the same as the notebook.
- `test_model.py` prints one line per applicant (A and E approve, B review, C and D decline) and ends with `All checks passed.`

What the saved model expects:
1. **Input:** the 10 columns listed in `artifacts/model_metadata.json`, as raw values (e.g. `grade_subgrade = "C3"`).
2. **Output:** the probability that the loan is paid back.
3. **Tiers:** decline below 0.77; review 0.77–0.89; approve at 0.89 or above.


### 4. View or rerun the notebooks (optional)
Step 3 already saved every table and chart inside the notebooks. Use this step only to look at them, or to rerun cells one at a time.

**Option A: VS Code**
1. In the terminal (environment active, in the project folder), open VS Code:
   ```
   code .
   ```
   The `.` means "this folder". Open the project folder itself, not `src/`, so the paths `data/` and `reports/` work.
   If `code` is not recognized:
   - **Windows:** in VS Code, use **File → Open Folder** and pick the project folder.
   - **Mac:** in VS Code, press `Cmd+Shift+P` and run **Shell Command: Install 'code' command in PATH**, then open a new terminal.
2. Install the **Python** and **Jupyter** extensions by Microsoft (Extensions panel: `Ctrl+Shift+X`, Mac `Cmd+Shift+X`). One time only.
3. Open a notebook → click **Select Kernel** in the upper-right corner → **Python Environments** → `venv`.
4. Read the saved outputs, or click **Run All** to rerun.
5. To run a `.py` file: press `Ctrl+Shift+P` (Mac `Cmd+Shift+P`) → **Python: Select Interpreter** → `venv`, open the file, and click **▶ Run Python File** in the upper-right corner.

**Option B: GitHub (nothing to install)**
Open `01_eda.ipynb` or `02_modeling.ipynb` on the repository page. GitHub shows the saved tables, charts and interpretations. Viewing only; it cannot rerun cells.

### 5. Loan scoring app (FastAPI), data check (MLOps), and Docker
The saved model also runs as a small web app for loan officers and their managers. It has three parts:
1. **Scoring page** (`/`): a form for one applicant's 10 fields, with buttons that fill in the five invented example applicants. After **Score applicant**, it shows:
   - the **decision**: Approve (payback probability 0.89 or above), Review (0.77 to 0.89), or Decline (below 0.77), and the next step;
   - the **chance the loan is paid back**, on a bar that marks the two cutoffs;
   - how often loans in that tier were **not paid back on the held-out test set** (3.7% / 15.3% / 66.8%);
   - for Review and Decline, up to **three main risk factors**: the applicant's own details that clearly lower the score (LightGBM per-applicant contribution of at least 0.2 in log-odds). Each shows how the applicant compares with other borrowers and what the officer should check; for Decline it also shows the reason to give the applicant, in the wording of the Regulation B sample notice (Form C-1). The lender's grade and interest rate (set by the lender) and marital status (a protected basis under the Equal Credit Opportunity Act) are never listed as reasons. The comparisons use `artifacts/reference_stats.json`, aggregate statistics of the training set written by `src/train.py` (no data rows).
   Missing or out-of-range inputs (for example, a credit score above 850) are highlighted with a plain message.
2. **File scoring and data check** (Step 3 on the same page, for managers): upload a CSV of up to 10,000 applications with the same 10 columns (a blank template can be downloaded from the page). Before scoring, the page shows the file name, the number of rows, and whether all 10 fields were found; **Score this file** starts the scoring. It then shows:
   - the number and share of **Approve / Review / Decline** decisions, next to the shares on the test set (61.7% / 15.0% / 23.3%);
   - a **data check** that compares this group of applicants with the training data, field by field, using the population stability index (PSI): under 0.10 stable, 0.10 to 0.25 some shift, 0.25 or more major shift. Each result comes with a plain next step for the manager; a major shift means the scores are less reliable and the test-set default rates may not apply. The check uses the training-set shares in `artifacts/reference_stats.json` and needs at least 100 scored rows;
   - a **download** of every row with the payback probability, decision, main risk factors, and an error message for rows that could not be scored.
   Two invented example files are included: `examples/batch_typical.csv` (expected: **Similar to training data**) and `examples/batch_shifted.csv` (expected: **Check before use**, with major shifts in annual income, debt-to-income ratio, and employment status). `python src/make_batch_examples.py` rebuilds them from `artifacts/reference_stats.json` only, so they contain no Kaggle rows.
3. **API** (`POST /predict`, `POST /predict/batch`, `GET /health`): the same scoring for other systems, documented at `/docs`. Invalid input returns status **422** with the name of the wrong field; in a batch, a bad row gets an error message and the other rows are still scored.

#### 5.1 Run the app on your computer
With the environment active, in the project folder:
```
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```
Leave this terminal open. Then:
1. Open **http://127.0.0.1:8000** and click an example, such as **B · borderline**. Expected: **Review**, 82.5% chance of payback, three risk factors.
2. Scroll to **Step 3** and click **Try example: typical file**, then **Try example: shifted file**. Expected: 1,000 rows scored each time; the data check says **Similar to training data** for the typical file and **Check before use** for the shifted file.
3. In a second terminal (environment active, project folder), run the automatic check:
   ```
   python tests/check_api.py
   ```
   Expected: one line per invented applicant (A and E Approve, B Review, C and D Decline); the five applicants scored as a batch with the same results; the two example files scored with the expected data check; three invalid requests rejected with 422; the home page available; and `All API checks passed.`

Press `Ctrl+C` in the first terminal to stop the app.

#### 5.2 Run the same app in Docker
Requires Docker Desktop (running). In the project folder:
```
docker build -t loan-payback-api .
docker run --rm --name loan-payback-api -p 127.0.0.1:8000:8000 loan-payback-api
```
The first build downloads a Python image and packages and can take several minutes. The image contains `app.py`, the page in `static/`, the saved model in `artifacts/`, the invented examples, and the packages in `requirements.txt`; it does not contain any Kaggle data. When the container is running, repeat steps 1 to 3 of 5.1: the results must be the same. Stop it with:
```
docker stop loan-payback-api
```
