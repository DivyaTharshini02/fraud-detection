from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DROP_COLS = ["PolicyNumber", "RepNumber"]

MONTH_MAP = {
    "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
    "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
    "January": 1, "February": 2, "March": 3, "April": 4, "May": 5, "June": 6,
    "July": 7, "August": 8, "September": 9, "October": 10, "November": 11, "December": 12,
}
DOW_MAP = {
    "Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3,
    "Friday": 4, "Saturday": 5, "Sunday": 6,
    "Mon": 0, "Tue": 1, "Wed": 2, "Thu": 3, "Fri": 4, "Sat": 5, "Sun": 6,
}


def find_csv_dataset(base_dir: Path) -> Path:
    preferred = base_dir / "Data" / "fraud_oracle.csv"
    if preferred.exists():
        return preferred
    data_dir = base_dir / "Data"
    if data_dir.exists():
        csv_files = sorted(data_dir.glob("*.csv"))
        if csv_files:
            return csv_files[0]
    root_csvs = sorted(base_dir.glob("*.csv"))
    if root_csvs:
        return root_csvs[0]
    raise FileNotFoundError("No .csv dataset found in Data/ or project root.")


def encode_target(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(series):
        cleaned = pd.to_numeric(series, errors="coerce")
        if cleaned.isna().any():
            raise ValueError("Target column 'FraudFound_P' contains non-numeric/NaN values.")
        return (cleaned > 0).astype(int).to_numpy()

    normalized = series.astype(str).str.strip().str.lower()
    mapping = {"1": 1, "0": 0, "yes": 1, "no": 0, "true": 1, "false": 0, "fraud": 1, "legit": 0}
    mapped = normalized.map(mapping)
    if mapped.isna().any():
        bad_vals = series[mapped.isna()].unique().tolist()
        raise ValueError(f"Unrecognized target values in 'FraudFound_P': {bad_vals}")
    return mapped.astype(int).to_numpy()


def prepare_training_features(df: pd.DataFrame, target_col: str = "FraudFound_P"):
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found. Columns: {list(df.columns)}")

    work = df.copy()
    y = encode_target(work[target_col])

    if "Month" in work.columns:
        m_num = work["Month"].astype(str).str.strip().map(MONTH_MAP)
        if m_num.notna().sum() > 0:
            work["Month_num"] = m_num
    if "MonthClaimed" in work.columns:
        mc_num = work["MonthClaimed"].astype(str).str.strip().map(MONTH_MAP)
        if mc_num.notna().sum() > 0:
            work["MonthClaimed_num"] = mc_num
    if "DayOfWeek" in work.columns:
        d_num = work["DayOfWeek"].astype(str).str.strip().map(DOW_MAP)
        if d_num.notna().sum() > 0:
            work["DayOfWeek_num"] = d_num
    if "DayOfWeekClaimed" in work.columns:
        dc_num = work["DayOfWeekClaimed"].astype(str).str.strip().map(DOW_MAP)
        if dc_num.notna().sum() > 0:
            work["DayOfWeekClaimed_num"] = dc_num

    if {"MonthClaimed_num", "Month_num"}.issubset(work.columns):
        work["Month_claim_lag"] = (work["MonthClaimed_num"] - work["Month_num"]) % 12
    if "DayOfWeek_num" in work.columns:
        work["Weekend_accident"] = work["DayOfWeek_num"].isin([5, 6]).astype(int)

    cols_to_drop = [target_col] + [c for c in DEFAULT_DROP_COLS if c in work.columns]
    X = work.drop(columns=cols_to_drop, errors="ignore")
    return X, y


def find_cost_optimal_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    cost_fp: float = 25.0,
    cost_fn: float = 500.0,
    min_precision: float = 0.15,
) -> tuple[float, float]:
    precisions, _recalls, thresholds = precision_recall_curve(y_true, y_proba)
    p_valid = precisions[:-1]

    best_threshold: float | None = None
    best_expected_cost = float("inf")

    for thresh, prec in zip(thresholds, p_valid):
        if prec < min_precision:
            continue
        preds = (y_proba >= thresh).astype(int)
        fn = np.sum((y_true == 1) & (preds == 0))
        fp = np.sum((y_true == 0) & (preds == 1))
        expected_cost = float(fn * cost_fn + fp * cost_fp)
        if expected_cost < best_expected_cost:
            best_expected_cost = expected_cost
            best_threshold = float(thresh)

    if best_threshold is None:
        for thresh in np.unique(np.append(thresholds, 0.50)):
            preds = (y_proba >= thresh).astype(int)
            fn = np.sum((y_true == 1) & (preds == 0))
            fp = np.sum((y_true == 0) & (preds == 1))
            expected_cost = float(fn * cost_fn + fp * cost_fp)
            if expected_cost < best_expected_cost:
                best_expected_cost = expected_cost
                best_threshold = float(thresh)

    return float(best_threshold), best_expected_cost


def evaluate_thresholds(
    y_true: np.ndarray,
    oof_proba: np.ndarray,
    thresholds_to_test: list[float],
    cost_fp: float,
    cost_fn: float,
) -> pd.DataFrame:
    rows = []
    for thresh in thresholds_to_test:
        preds = (oof_proba >= thresh).astype(int)
        review_pct = 100.0 * float(preds.mean())
        fraud_recall = recall_score(y_true, preds, pos_label=1, zero_division=0)
        fraud_precision = precision_score(y_true, preds, pos_label=1, zero_division=0)
        fn = int(np.sum((y_true == 1) & (preds == 0)))
        fp = int(np.sum((y_true == 0) & (preds == 1)))
        expected_cost = float(fn * cost_fn + fp * cost_fp)

        print(f"\nThreshold {thresh:.2f}:")
        print(classification_report(y_true, preds, target_names=["Legit", "Fraud"], zero_division=0))
        print(f"Estimated daily review volume at this threshold: {review_pct:.1f}% of claims")

        rows.append({
            "threshold": thresh,
            "fraud_recall": round(fraud_recall, 4),
            "fraud_precision": round(fraud_precision, 4),
            "review_volume_pct": round(review_pct, 1),
            "fn": fn,
            "fp": fp,
            "expected_cost": round(expected_cost, 2),
        })

    summary_df = pd.DataFrame(rows)
    print("\n=== Threshold Comparison Summary ===")
    print(summary_df.to_string(index=False))
    return summary_df


def main(cost_fp: float = 25.0, cost_fn: float = 500.0, min_precision: float = 0.15) -> None:
    csv_path = find_csv_dataset(BASE_DIR)
    print(f"Loading dataset from: {csv_path}")
    df = pd.read_csv(csv_path)

    X, y = prepare_training_features(df, target_col="FraudFound_P")
    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=["number"]).columns.tolist()

    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, numeric_cols),
            ("cat", cat_pipeline, categorical_cols),
        ]
    )

    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", clf),
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_proba = cross_val_predict(pipeline, X, y, cv=cv, method="predict_proba")[:, 1]

    best_thresh, best_cost = find_cost_optimal_threshold(
        y_true=y,
        y_proba=oof_proba,
        cost_fp=cost_fp,
        cost_fn=cost_fn,
        min_precision=min_precision,
    )
    print(f"\nRecommended threshold: {best_thresh:.4f} (Expected cost: {best_cost:.2f})")

    evaluate_thresholds(
        y_true=y,
        oof_proba=oof_proba,
        thresholds_to_test=[0.05, 0.10, 0.15, 0.20, 0.25],
        cost_fp=cost_fp,
        cost_fn=cost_fn,
    )


if __name__ == "__main__":
    main(cost_fp=25.0, cost_fn=500.0, min_precision=0.15)