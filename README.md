# Credit Default Prediction & Scorecard Pipeline

An end-to-end reference implementation for predicting loan default risk from origination-time application data. It builds a traditional Weight of Evidence (WoE) logistic scorecard and a monotonic LightGBM model, evaluates them on chronological vintages, maps probability of default (PD) to a 300–850 score, and serves predictions through FastAPI.

The included data is synthetic and intended for development and demonstration. It is not evidence of real-world credit performance. The Kaggle path expects a locally obtained LendingClub `accepted_2007_to_2018Q4.csv`; the file is not bundled in this repository.

## Business overview

The pipeline estimates the probability that a loan will become `Charged Off` or `Default`. Fully paid loans are non-defaults. Applicants with incomplete or non-terminal outcomes are excluded from supervised training. Outputs include PD, a scaled credit score, a Low/Medium/High risk band, decile performance, drift indicators, and SHAP-derived risk factors.

## Architecture

```text
Raw CSV → cleaning and outcome labels → chronological train / validation / OOT
       → train-only feature processing and WoE / IV → logistic scorecard + LightGBM
       → metrics, score scaling, SHAP explanations, PSI / CSI monitoring → FastAPI
```

| Path | Responsibility |
| --- | --- |
| `src/generate_data.py` | Reproducible 50,000-row synthetic LendingClub-style data (2016–2018) |
| `src/ingest.py` | Synthetic generator or local Kaggle CSV ingestion |
| `src/data_prep.py` | Status-to-target mapping and chronological split files |
| `src/features.py` | Origination-time financial and behavioral ratios; input allowlist prevents performance-field leakage |
| `src/woe_iv.py` | Train-fitted WoE binning, IV ranking, and feature selection |
| `src/train.py` | WoE logistic regression, Optuna-tuned monotonic LightGBM, MLflow tracking |
| `src/evaluate.py` | ROC-AUC, PR-AUC, KS, Gini, decile tables, ROC/KS plots |
| `src/scorecard.py` | PDO-based PD-to-score transformation and risk bands |
| `src/explain.py` | Global SHAP plot and applicant-level adverse risk factors |
| `src/monitoring.py` | Score PSI and top-feature CSI |
| `run_pipeline.py` | End-to-end orchestration |
| `api/main.py` | `/health` and `/predict` scoring API |

The default vintage boundaries are train through December 2016, validation in 2017, and OOT in 2018. WoE maps, IV selection, and LightGBM missing-value medians are fit on train. Optuna uses validation only; OOT is reserved for final evaluation and drift comparison. LightGBM constraints specify non-decreasing default risk for selected risk features such as DTI, interest rate, delinquencies, utilization, and inquiry velocity, and non-increasing risk for annual income and employment length.

## Metrics and outputs

Metrics are computed from each run; no performance numbers are asserted in this README. After a successful run, see `artifacts/metrics.json` and `artifacts/monitoring.json`.

| Metric | Interpretation | Output |
| --- | --- | --- |
| ROC-AUC | Ranking quality across thresholds | `metrics.json` |
| PR-AUC | Precision-recall performance, useful for imbalanced defaults | `metrics.json` |
| KS | Maximum gap between cumulative default and non-default distributions | `metrics.json`, `ks_curve.png` |
| Gini | `2 × ROC-AUC − 1` | `metrics.json` |
| Decile bad rate / default capture | Default concentration by descending predicted risk | `*_deciles.csv` |
| Score PSI | Population stability between train and OOT score distributions | `monitoring.json` |
| Feature CSI | Stability for the top IV-ranked features | `monitoring.json` |

Artifacts also include `model_bundle.pkl`, `woe_iv.csv`, `training_params.json`, `roc_curve.png`, `shap_summary.png`, and a serialized `shap_explainer.pkl`. Data and generated artifacts are gitignored and should be generated in the local environment before serving or building the Docker image.

## Setup and synthetic pipeline

Commands below use PowerShell on Windows and assume Python 3.11 and Git are installed. Run them from the repository root.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python run_pipeline.py
```

The default run creates 50,000 synthetic applications, trains models, writes metrics and plots under `artifacts/`, and produces the processed CSV splits under `data/processed/`. To reduce tuning time for a development run, pass fewer trials, for example `python run_pipeline.py --trials 5`.

## Run with Kaggle LendingClub data

Download `accepted_2007_to_2018Q4.csv` from Kaggle yourself and place it in `data/raw/` (the CSV is intentionally not committed). Then run:

```powershell
python run_pipeline.py --source kaggle --input data/raw/accepted_2007_to_2018Q4.csv
```

The pipeline uses only a defined set of application/origination columns. Payment history, recoveries, settlement outcomes, and other post-origination fields are excluded even if present in the source CSV.

## Tests

```powershell
python -m pytest -q
```

The unit tests cover feature ratios and leakage exclusion, PDO score math, and the FastAPI `/predict` endpoint. They have not been run in the authoring environment because no Python interpreter was available there.

## Run the API locally

Run the pipeline first so `artifacts/model_bundle.pkl` exists, then start FastAPI:

```powershell
uvicorn api.main:app --reload
```

Check service health:

```powershell
curl.exe http://127.0.0.1:8000/health
```

Score an application (the endpoint expects origination-time inputs):

```powershell
curl.exe -X POST "http://127.0.0.1:8000/predict" `
  -H "Content-Type: application/json" `
  -d '{"loan_amnt":12000,"funded_amnt":12000,"annual_inc":72000,"dti":18.5,"int_rate":12.4,"installment":401.2,"term":"36 months","grade":"B","emp_length":5,"home_ownership":"RENT","purpose":"debt_consolidation","revol_util":55,"inq_last_6mths":1,"delinq_2yrs":0,"open_acc":8,"total_acc":20}'
```

The response contains `pd`, `credit_score`, `risk_band`, and `top_3_risk_factors`. API docs are available at `http://127.0.0.1:8000/docs`.

## Docker

Generate the model bundle first, then build and run the scoring service:

```powershell
python run_pipeline.py
docker build -t credit-risk-scorecard .
docker run --rm -p 8000:8000 credit-risk-scorecard
```

In another terminal, verify the container with `curl.exe http://127.0.0.1:8000/health` and send the same JSON body to `POST /predict` as in the local API example. The image copies the generated model bundle from `artifacts/`; building before running the pipeline results in a container without a loaded model.

## MLflow

Training records parameters, validation metrics, and model artifacts in a local SQLite MLflow store at `artifacts/mlflow.db`. To view runs after training, use:

```powershell
mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db
```
