# Auto Insurance Fraud Detection API

An end-to-end auto insurance claim fraud detection service built with **FastAPI**, **scikit-learn / Random Forest**, a static HTML triage UI, **Docker**, and a `pytest` test suite.

## Model Performance & Operating Threshold

Evaluated via `eval_metrics.py` and cost-threshold tuning (`tune_cost_threshold.py`), using a default operating threshold of **0.27** to prioritize catching fraudulent claims while keeping manual review volume manageable:

| Metric | Value | Notes |
| :--- | :--- | :--- |
| **ROC-AUC** | `0.9796` | Overall ranking performance across thresholds |
| **PR-AUC** | `0.9044` | Precision-recall performance on imbalanced fraud claims |
| **Operating Threshold** | `0.27` | Tuned threshold for production triage |
| **Recall** | `89.27%` | Catches ~9 out of 10 fraudulent claims |
| **Precision** | `51.08%` | Precision at the `0.27` threshold |
| **F1 Score** | `0.6498` | Harmonic mean of precision and recall at `0.27` |
| **Review Volume** | `10.5%` | Share of claims routed for review at `0.27` |

For full threshold trade-offs and business impact notes, see [`STAKEHOLDER_REPORT.md`](STAKEHOLDER_REPORT.md).

## Project Structure

* `app/` — FastAPI application (`main.py`), request/response schemas (`schemas.py`), and health/monitoring/prediction endpoints
* `static/index.html` — Browser-based triage frontend served by the API
* `scripts/` — Feature refinement (`refine_features.py`), baseline saving (`save_baseline.py`), and threshold tuning (`tune_threshold.py`)
* `tests/` — Automated unit, API, scenario payload, and monitoring tests (`pytest`)
* `eval_metrics.py` — Evaluation script computing ROC-AUC, PR-AUC, threshold metrics (`0.10`–`0.50`), and precision-recall plots
* `tune_cost_threshold.py` — Cost-sensitive threshold optimization script
* `fraud_detection.ipynb` — Exploratory analysis, modeling, and experimentation notebook
* `STAKEHOLDER_REPORT.md` — Summary of model performance, threshold selection, and stakeholder trade-offs
* `Dockerfile` & `.dockerignore` — Container build definition and build context exclusions

> **Local Artifacts:** Large or local-only files such as `artifacts/fraud_rf_bundle.joblib`, `Data/fraud_oracle.csv`, `outputs/`, and `.venv/` are excluded via `.gitignore` and should be placed locally on the machine or baked into your container image before running inference or evaluation.

## Local Setup & Testing

1. **Create and activate a virtual environment, then install dependencies:**

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install --upgrade pip
   pip install -r requirements.txt
