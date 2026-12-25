# Insurance Fraud Detection & Triage System

End-to-end insurance claim fraud detection service built with **FastAPI**, **scikit-learn**, **Prometheus metrics**, and a static triage web UI, backed by `Data/fraud_oracle.csv` (15,420 claims, ~6% fraud rate).

## Features
- **Inference API (`POST /predict_fraud`)**: Strict Pydantic validation (`ClaimInput`, `FraudPredictionResponse`), feature mapping (`NumberOfSupplements` -> `NumberOfSuppliments`), and query-parameter threshold override (`0.01`–`0.50`, returning `422` outside bounds).
- **Risk Triage Tiers**: `auto_approve`, `manual_review` (default cutoff `0.10`), and `high_priority_siu` (`>= max(0.25, active_threshold)`).
- **Triage Web UI (`/`)**: Interactive form with API health badge, preset claims, threshold control, and risk-tier badges.
- **Monitoring & Metrics**: `GET /monitoring` tracks probability drift (>2 SD), SIU rate (>15%), and alert rate (>60%); `GET /metrics` exposes Prometheus counters, histogram, and gauges.

## Setup & Run
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install prometheus-client
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000