from collections import deque
from contextlib import asynccontextmanager
import math
from pathlib import Path
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import joblib
import numpy as np
import pandas as pd

from app.schemas import ClaimInput, FraudPredictionResponse

try:
    from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_PATH = BASE_DIR / "artifacts" / "fraud_rf_bundle.joblib"
STATIC_DIR = BASE_DIR / "static"
OPTIMAL_THRESHOLD = 0.27

DEFAULT_BASELINE_MEAN = 0.06
DEFAULT_BASELINE_STD = 0.12
RECENT_WINDOW_SIZE = 1000
CLAIM_LOG_SIZE = 2000

NON_FEATURE_COLS = {"ClaimantName", "FraudFound_P"}

MONTH_MAP = {
    "Jan": 1,
    "Feb": 2,
    "Mar": 3,
    "Apr": 4,
    "May": 5,
    "Jun": 6,
    "Jul": 7,
    "Aug": 8,
    "Sep": 9,
    "Oct": 10,
    "Nov": 11,
    "Dec": 12,
}
DOW_MAP = {
    "Monday": 0,
    "Tuesday": 1,
    "Wednesday": 2,
    "Thursday": 3,
    "Friday": 4,
    "Saturday": 5,
    "Sunday": 6,
}

if PROMETHEUS_AVAILABLE:
    FRAUD_TIER_COUNTER = Counter(
        "fraud_triage_tier_total",
        "Total claims classified into each risk tier",
        ["risk_tier"],
    )
    FRAUD_PROBA_HISTOGRAM = Histogram(
        "fraud_probability_distribution",
        "Distribution of predicted fraud probabilities",
        buckets=[0.05, 0.10, 0.15, 0.20, 0.25, 0.40, 0.60, 0.80, 1.0],
    )
    FRAUD_ALERT_RATE_GAUGE = Gauge(
        "fraud_recent_alert_rate",
        "Share of recent claims requiring review (0.0 to 1.0)",
    )
    FRAUD_SIU_RATE_GAUGE = Gauge(
        "fraud_recent_siu_rate",
        "Share of recent claims in high_priority_siu tier (0.0 to 1.0)",
    )


def _normalize_name(name: Any) -> str:
    if not isinstance(name, str):
        return ""
    return " ".join(name.strip().lower().split())


def _claim_fingerprint(payload: dict[str, Any]) -> tuple[Any, ...]:
    return (
        payload.get("PolicyNumber"),
        payload.get("Year"),
        payload.get("MonthClaimed"),
        payload.get("WeekOfMonthClaimed"),
        payload.get("DayOfWeekClaimed"),
        payload.get("Fault"),
        payload.get("BasePolicy"),
        payload.get("Deductible"),
    )


def _evaluate_repeat_claims(
    app: FastAPI,
    payload: dict[str, Any],
    *,
    record: bool = True,
) -> tuple[str, int, bool]:
    claim_log: deque[dict[str, Any]] | None = getattr(app.state, "claim_log", None)
    if claim_log is None:
        claim_log = deque(maxlen=CLAIM_LOG_SIZE)
        app.state.claim_log = claim_log

    raw_name = payload.get("ClaimantName")
    norm_name = _normalize_name(raw_name)
    display_name = " ".join(raw_name.strip().split()) if isinstance(raw_name, str) and raw_name.strip() else ""
    policy_num = payload.get("PolicyNumber")
    fingerprint = _claim_fingerprint(payload)

    repeat_count = sum(
        1
        for entry in claim_log
        if (norm_name and entry.get("norm_name") == norm_name)
        or (policy_num is not None and entry.get("policy_number") == policy_num)
    )
    is_duplicate = any(entry.get("fingerprint") == fingerprint for entry in claim_log)

    if record:
        claim_log.append(
            {
                "ts": time.time(),
                "claimant_name": display_name or None,
                "norm_name": norm_name,
                "policy_number": policy_num,
                "fingerprint": fingerprint,
            }
        )

    return display_name, repeat_count, is_duplicate


def build_features(payload: dict[str, Any], drop_cols: list[str]) -> pd.DataFrame:
    model_payload = {k: v for k, v in payload.items() if k not in NON_FEATURE_COLS}
    df = pd.DataFrame([model_payload])
    if "NumberOfSupplements" in df.columns and "NumberOfSuppliments" not in df.columns:
        df["NumberOfSuppliments"] = df["NumberOfSupplements"]

    df["Month_num"] = df["Month"].map(MONTH_MAP)
    df["MonthClaimed_num"] = df["MonthClaimed"].map(MONTH_MAP)
    df["DayOfWeek_num"] = df["DayOfWeek"].map(DOW_MAP)
    df["DayOfWeekClaimed_num"] = df["DayOfWeekClaimed"].map(DOW_MAP)

    df["Month_claim_lag"] = (df["MonthClaimed_num"] - df["Month_num"]) % 12
    df["Weekend_accident"] = df["DayOfWeek_num"].isin([5, 6]).astype(int)

    cols_to_drop = [c for c in drop_cols if c in df.columns]
    extra_drop = [c for c in NON_FEATURE_COLS if c in df.columns]
    return df.drop(columns=cols_to_drop + extra_drop, errors="ignore")


def _record_prediction(app: FastAPI, proba: float, risk_tier: str, requires_review: bool) -> None:
    history: deque[dict[str, Any]] = app.state.recent_predictions
    history.append({
        "ts": time.time(),
        "proba": proba,
        "risk_tier": risk_tier,
        "requires_review": requires_review,
    })

    total = len(history)
    if total > 0:
        alert_rate = sum(1 for item in history if item["requires_review"]) / total
        siu_rate = sum(1 for item in history if item["risk_tier"] == "high_priority_siu") / total
    else:
        alert_rate = 0.0
        siu_rate = 0.0

    if PROMETHEUS_AVAILABLE:
        FRAUD_TIER_COUNTER.labels(risk_tier=risk_tier).inc()
        FRAUD_PROBA_HISTOGRAM.observe(proba)
        FRAUD_ALERT_RATE_GAUGE.set(alert_rate)
        FRAUD_SIU_RATE_GAUGE.set(siu_rate)


def _get_top_feature_importances(bundle: dict[str, Any], top_n: int = 5) -> list[dict[str, Any]]:
    model = bundle.get("model")
    preprocessor = bundle.get("preprocessor")
    if model is None or not hasattr(model, "feature_importances_"):
        return []

    importances = np.asarray(model.feature_importances_, dtype=float)
    feature_names: list[str] | None = None

    if preprocessor is not None and hasattr(preprocessor, "get_feature_names_out"):
        raw_names = np.asarray(preprocessor.get_feature_names_out())
        selector = bundle.get("selector")
        if (
            selector is not None
            and hasattr(selector, "estimator")
            and hasattr(selector.estimator, "feature_importances_")
        ):
            sel_imp = np.asarray(selector.estimator.feature_importances_, dtype=float)
            thresh = (
                float(np.mean(sel_imp))
                if selector.threshold == "mean"
                else float(selector.threshold)
            )
            above = np.flatnonzero(sel_imp >= thresh)
            ordered = above[np.argsort(-sel_imp[above])]
            max_f = selector.max_features if selector.max_features is not None else len(ordered)
            keep_idx = np.sort(ordered[:max_f])
            if len(keep_idx) == len(importances) and len(raw_names) > int(np.max(keep_idx)):
                feature_names = raw_names[keep_idx].tolist()
        elif len(raw_names) == len(importances):
            feature_names = raw_names.tolist()

    if feature_names is None or len(feature_names) != len(importances):
        feature_names = [f"feature_{i}" for i in range(len(importances))]

    top_idx = np.argsort(-importances)[:top_n]
    return [
        {"feature": feature_names[int(i)], "importance": round(float(importances[int(i)]), 4)}
        for i in top_idx
    ]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.bundle = None
    app.state.load_error = None
    app.state.recent_predictions = deque(maxlen=RECENT_WINDOW_SIZE)
    app.state.claim_log = deque(maxlen=CLAIM_LOG_SIZE)
    try:
        if not ARTIFACT_PATH.exists():
            raise FileNotFoundError(f"Artifact not found at {ARTIFACT_PATH}")
        bundle = joblib.load(ARTIFACT_PATH)
        for key in ("preprocessor", "model"):
            if key not in bundle:
                raise KeyError(f"Artifact missing required key: '{key}'")
        app.state.bundle = bundle
    except Exception as exc:
        app.state.load_error = str(exc)
    yield


app = FastAPI(title="Fraud Detection API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        "http://127.0.0.1:5500",
        "http://localhost:5173",
        "http://localhost:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health(request: Request) -> dict[str, Any]:
    bundle = getattr(request.app.state, "bundle", None)
    load_error = getattr(request.app.state, "load_error", None)
    loaded = bundle is not None
    default_threshold = (
        float(bundle.get("threshold", OPTIMAL_THRESHOLD)) if loaded else OPTIMAL_THRESHOLD
    )
    return {
        "status": "ok" if loaded else "degraded",
        "model_loaded": loaded,
        "threshold": default_threshold,
        "error": load_error,
    }


@app.get("/monitoring")
async def monitoring(request: Request) -> dict[str, Any]:
    bundle = getattr(request.app.state, "bundle", None) or {}
    baseline = bundle.get("monitoring_baseline") or {}
    train_mean = float(baseline.get("proba_mean", DEFAULT_BASELINE_MEAN))
    train_std = float(baseline.get("proba_std", DEFAULT_BASELINE_STD))
    top_features = _get_top_feature_importances(bundle, top_n=5)

    history: deque[dict[str, Any]] = getattr(request.app.state, "recent_predictions", deque())
    count = len(history)

    if count == 0:
        return {
            "sample_count": 0,
            "recent_proba_mean": None,
            "train_proba_mean": train_mean,
            "train_proba_std": train_std,
            "std_shifts": 0.0,
            "tier_counts": {
                "auto_approve": 0,
                "manual_review": 0,
                "high_priority_siu": 0,
            },
            "siu_rate": 0.0,
            "alert_rate": 0.0,
            "threshold_drift": False,
            "alerts": [],
            "top_features": top_features,
            "status": "ok",
        }

    recent_mean = sum(item["proba"] for item in history) / count
    std_shifts = abs(recent_mean - train_mean) / train_std if train_std > 0 else 0.0

    tier_counts = {
        "auto_approve": sum(1 for item in history if item["risk_tier"] == "auto_approve"),
        "manual_review": sum(1 for item in history if item["risk_tier"] == "manual_review"),
        "high_priority_siu": sum(1 for item in history if item["risk_tier"] == "high_priority_siu"),
    }
    siu_rate = tier_counts["high_priority_siu"] / count
    alert_rate = sum(1 for item in history if item["requires_review"]) / count

    default_threshold = float(bundle.get("threshold", OPTIMAL_THRESHOLD))
    above_threshold_rate = sum(1 for item in history if item["proba"] >= default_threshold) / count
    threshold_drift = bool(
        (std_shifts > 2.0 and not math.isnan(std_shifts)) or above_threshold_rate > 0.20
    )

    alerts: list[str] = []
    if std_shifts > 2.0 and not math.isnan(std_shifts):
        alerts.append(
            f"Fraud probability mean shifted {std_shifts:.2f} SD from training ({recent_mean:.4f} vs {train_mean:.4f})"
        )
    if threshold_drift:
        alerts.append(
            f"Threshold drift detected at {default_threshold:.2f} (above-threshold rate {above_threshold_rate:.1%})"
        )
    if siu_rate > 0.15:
        alerts.append(f"High-priority SIU tier at {siu_rate:.1%} (> 15.0% limit)")
    if alert_rate > 0.60:
        alerts.append(f"Total alert rate at {alert_rate:.1%} (> 60.0% recalibration threshold)")

    return {
        "sample_count": count,
        "recent_proba_mean": round(recent_mean, 4),
        "train_proba_mean": round(train_mean, 4),
        "train_proba_std": round(train_std, 4),
        "std_shifts": round(std_shifts, 2),
        "tier_counts": tier_counts,
        "siu_rate": round(siu_rate, 4),
        "alert_rate": round(alert_rate, 4),
        "threshold_drift": threshold_drift,
        "alerts": alerts,
        "top_features": top_features,
        "status": "alert" if alerts else "ok",
    }


@app.get("/metrics")
async def metrics() -> Response:
    if not PROMETHEUS_AVAILABLE:
        raise HTTPException(
            status_code=501,
            detail="prometheus_client is not installed. Run: pip install prometheus-client",
        )
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict_fraud", response_model=FraudPredictionResponse)
async def predict_claim(
    claim: ClaimInput,
    request: Request,
    threshold: float | None = Query(
        default=None,
        ge=0.01,
        le=0.50,
        description="Risk threshold between 0.01 and 0.50",
    ),
) -> FraudPredictionResponse:
    if threshold is not None and not (0.01 <= threshold <= 0.50):
        raise HTTPException(
            status_code=422,
            detail="Threshold must be between 0.01 and 0.50",
        )

    bundle = getattr(request.app.state, "bundle", None)
    load_error = getattr(request.app.state, "load_error", "not loaded")
    if bundle is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model unavailable: {load_error or 'not loaded'}",
        )

    start = time.perf_counter()
    payload = claim.model_dump()
    display_name, repeat_count, is_duplicate = _evaluate_repeat_claims(
        request.app, payload, record=False
    )

    drop_cols = bundle.get("drop_cols", ["PolicyNumber", "RepNumber"])
    active_threshold = (
        float(threshold)
        if threshold is not None
        else float(bundle.get("threshold", OPTIMAL_THRESHOLD))
    )

    try:
        features_df = build_features(payload, drop_cols)
        X_proc = bundle["preprocessor"].transform(features_df)

        selector = bundle.get("selector")
        X_final = selector.transform(X_proc) if selector is not None else X_proc

        proba = float(bundle["model"].predict_proba(X_final)[0][1])
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Feature/shape mismatch: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    _evaluate_repeat_claims(request.app, payload, record=True)

    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    requires_review = proba >= active_threshold
    siu_cutoff = max(0.45, active_threshold)

    if proba >= siu_cutoff:
        risk_tier = "high_priority_siu"
    elif requires_review:
        risk_tier = "manual_review"
    else:
        risk_tier = "auto_approve"

    _record_prediction(request.app, proba=proba, risk_tier=risk_tier, requires_review=requires_review)

    details: dict[str, Any] = {
        "PolicyNumber": payload.get("PolicyNumber"),
        "selected_feature_count": int(X_final.shape[1]),
        "inference_ms": elapsed_ms,
        "repeat_claim_count": repeat_count,
        "duplicate_claim": is_duplicate,
    }
    if display_name:
        details["ClaimantName"] = display_name

    return FraudPredictionResponse(
        fraud_probability=round(proba, 4),
        requires_review=requires_review,
        threshold_used=active_threshold,
        risk_tier=risk_tier,
        repeat_claim_count=repeat_count,
        duplicate_claim=is_duplicate,
        details=details,
    )


if STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
