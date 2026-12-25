from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = BASE_DIR / "Data" / "fraud_oracle.csv"

MONTH_MAP = {
    "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
    "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
}
DOW_MAP = {
    "Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3,
    "Friday": 4, "Saturday": 5, "Sunday": 6,
}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()

    # Temporal features
    work["Month_num"] = work["Month"].astype(str).str.strip().map(MONTH_MAP)
    work["MonthClaimed_num"] = work["MonthClaimed"].astype(str).str.strip().map(MONTH_MAP)
    work["DayOfWeek_num"] = work["DayOfWeek"].astype(str).str.strip().map(DOW_MAP)
    work["DayOfWeekClaimed_num"] = work["DayOfWeekClaimed"].astype(str).str.strip().map(DOW_MAP)
    work["Month_claim_lag"] = (work["MonthClaimed_num"] - work["Month_num"]) % 12
    work["Weekend_accident"] = work["DayOfWeek_num"].isin([5, 6]).astype(int)

    # Domain interaction features
    work["No_police_and_no_witness"] = (
        (work["PoliceReportFiled"] == "No") & (work["WitnessPresent"] == "No")
    ).astype(int)
    work["PolicyHolder_fault_no_police"] = (
        (work["Fault"] == "Policy Holder") & (work["PoliceReportFiled"] == "No")
    ).astype(int)
    work["Zero_lag_claim"] = (work["Month_claim_lag"] == 0).astype(int)
    work["Recent_address_change"] = (
        ~work["AddressChange_Claim"].astype(str).str.lower().isin(["no change", "under 6 months"])
    ).astype(int)

    return work.drop(columns=["PolicyNumber", "RepNumber", "FraudFound_P"], errors="ignore")


def main() -> None:
    df = pd.read_csv(CSV_PATH)
    y = df["FraudFound_P"].astype(int).to_numpy()
    X = engineer_features(df)

    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=["number"]).columns.tolist()

    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])

    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=14,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    pipe = Pipeline([("preprocessor", preprocessor), ("model", clf)])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_proba = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]

    print(f"ROC-AUC: {roc_auc_score(y, oof_proba):.4f}")
    print(f"OOF proba mean={oof_proba.mean():.4f}, std={oof_proba.std():.4f}")
    for t in [0.10, 0.15, 0.20, 0.25, 0.30]:
        preds = (oof_proba >= t).astype(int)
        print(
            f"t={t:.2f} | recall={recall_score(y, preds):.4f} "
            f"| precision={precision_score(y, preds):.4f} "
            f"| review_vol={100 * preds.mean():.1f}%"
        )


if __name__ == "__main__":
    main()