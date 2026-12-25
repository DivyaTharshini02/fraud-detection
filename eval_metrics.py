from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

MONTH_MAP = {
    "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
    "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
}
DAY_MAP = {
    "Monday": 1, "Tuesday": 2, "Wednesday": 3, "Thursday": 4,
    "Friday": 5, "Saturday": 6, "Sunday": 7,
}


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "Month" in out.columns and "Month_num" not in out.columns:
        out["Month_num"] = out["Month"].map(MONTH_MAP)
    if "MonthClaimed" in out.columns and "MonthClaimed_num" not in out.columns:
        out["MonthClaimed_num"] = out["MonthClaimed"].map(MONTH_MAP)
    if "DayOfWeek" in out.columns and "DayOfWeek_num" not in out.columns:
        out["DayOfWeek_num"] = out["DayOfWeek"].map(DAY_MAP)
    if "DayOfWeekClaimed" in out.columns and "DayOfWeekClaimed_num" not in out.columns:
        out["DayOfWeekClaimed_num"] = out["DayOfWeekClaimed"].map(DAY_MAP)
    if "DayOfWeek" in out.columns and "Weekend_accident" not in out.columns:
        out["Weekend_accident"] = out["DayOfWeek"].isin(["Saturday", "Sunday"]).astype(int)
    if {"MonthClaimed_num", "Month_num"}.issubset(out.columns) and "Month_claim_lag" not in out.columns:
        lag = out["MonthClaimed_num"] - out["Month_num"]
        out["Month_claim_lag"] = np.where(lag < 0, lag + 12, lag)
    return out


def plot_pr_curve(y_true: np.ndarray, y_prob: np.ndarray, threshold: float, out_path: Path) -> None:
    precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)

    preds_t = (y_prob >= threshold).astype(int)
    p_t = precision_score(y_true, preds_t, zero_division=0)
    r_t = recall_score(y_true, preds_t, zero_division=0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 5))
    plt.plot(recall_curve, precision_curve, linewidth=2, label=f"PR Curve (AP = {ap:.4f})")
    plt.scatter([r_t], [p_t], color="red", zorder=5, label=f"Threshold {threshold:.2f} (P={p_t:.2f}, R={r_t:.2f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve — Auto Insurance Fraud Triage")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main() -> None:
    df = pd.read_csv(Path("Data") / "fraud_oracle.csv")
    df = add_engineered_features(df)

    target_col = "FraudFound_P"
    y = df[target_col].astype(int).to_numpy()
    X = df.drop(columns=[target_col])

    bundle = joblib.load(Path("artifacts") / "fraud_rf_bundle.joblib")
    drop_cols = bundle.get("drop_cols") or []
    X = X.drop(columns=[c for c in drop_cols if c in X.columns])

    X_trans = bundle["preprocessor"].transform(X)
    X_selected = bundle["selector"].transform(X_trans)
    oof_proba = bundle["model"].predict_proba(X_selected)[:, 1]

    threshold = 0.27
    ap = average_precision_score(y, oof_proba)
    plot_pr_curve(y, oof_proba, threshold, Path("outputs") / "precision_recall_curve.png")

    print(f"ROC-AUC: {roc_auc_score(y, oof_proba):.4f} | Average Precision (PR-AUC): {ap:.4f}")
    print(f"OOF proba mean={oof_proba.mean():.4f}, std={oof_proba.std():.4f}")

    for t in [0.10, 0.15, 0.20, 0.25, 0.27, 0.30, 0.40, 0.50]:
        preds = (oof_proba >= t).astype(int)
        print(
            f"t={t:.2f} | precision={precision_score(y, preds, zero_division=0):.4f} "
            f"| recall={recall_score(y, preds, zero_division=0):.4f} "
            f"| f1={f1_score(y, preds, zero_division=0):.4f} "
            f"| review_vol={100 * preds.mean():.1f}%"
        )
    print("Saved PR curve to: outputs\\precision_recall_curve.png")


if __name__ == "__main__":
    main()