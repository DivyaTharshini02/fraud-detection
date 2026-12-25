from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, make_scorer

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Data" / "fraud_oracle.csv"
ARTIFACT_PATH = BASE_DIR / "artifacts" / "fraud_rf_bundle.joblib"

MONTH_MAP = {
    "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
    "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
}
DOW_MAP = {
    "Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3,
    "Friday": 4, "Saturday": 5, "Sunday": 6,
}


def cost_scorer(y_true, y_pred, fn_cost: int = 15, fp_cost: int = 1) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return -(fn * fn_cost + fp * fp_cost)


# Ready to pass into cross_val_score / GridSearchCV if needed
scorer = make_scorer(cost_scorer, greater_is_better=True, fn_cost=15, fp_cost=1)


def prepare_features(df: pd.DataFrame, drop_cols: list[str]) -> pd.DataFrame:
    X = df.copy()
    if "NumberOfSupplements" in X.columns and "NumberOfSuppliments" not in X.columns:
        X["NumberOfSuppliments"] = X["NumberOfSupplements"]

    X["Month_num"] = X["Month"].map(MONTH_MAP)
    X["MonthClaimed_num"] = X["MonthClaimed"].map(MONTH_MAP)
    X["DayOfWeek_num"] = X["DayOfWeek"].map(DOW_MAP)
    X["DayOfWeekClaimed_num"] = X["DayOfWeekClaimed"].map(DOW_MAP)
    X["Month_claim_lag"] = (X["MonthClaimed_num"] - X["Month_num"]) % 12
    X["Weekend_accident"] = X["DayOfWeek_num"].isin([5, 6]).astype(int)

    cols_to_drop = [c for c in drop_cols if c in X.columns]
    return X.drop(columns=cols_to_drop + ["FraudFound_P"], errors="ignore")


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    bundle = joblib.load(ARTIFACT_PATH)

    y_true = df["FraudFound_P"].astype(int).to_numpy()
    drop_cols = bundle.get("drop_cols", ["PolicyNumber", "RepNumber"])

    X_df = prepare_features(df, drop_cols)
    X_proc = bundle["preprocessor"].transform(X_df)
    selector = bundle.get("selector")
    X_final = selector.transform(X_proc) if selector is not None else X_proc
    y_proba = bundle["model"].predict_proba(X_final)[:, 1]

    fn_cost, fp_cost = 15, 1
    thresholds = np.round(np.arange(0.01, 0.51, 0.01), 2)

    best_t = float(bundle.get("threshold", 0.10))
    best_score = float("-inf")
    best_stats = None

    print(f"Current bundle threshold: {bundle.get('threshold', 0.10)}")
    print(f"Evaluating {len(thresholds)} thresholds with fn_cost={fn_cost}, fp_cost={fp_cost}...\n")

    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        score = cost_scorer(y_true, y_pred, fn_cost=fn_cost, fp_cost=fp_cost)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        if score > best_score:
            best_score = score
            best_t = float(t)
            best_stats = (tn, fp, fn, tp)

    tn, fp, fn, tp = best_stats
    print(f"Best threshold: {best_t:.2f}")
    print(f"Lowest total cost: {-best_score} (score={best_score})")
    print(f"Confusion Matrix -> TP: {tp}, FP: {fp}, FN: {fn}, TN: {tn}")
    print(f"Review rate: {(tp + fp) / len(y_true):.1%} | Fraud caught (Recall): {tp / (tp + fn):.1%}")


if __name__ == "__main__":
    main()