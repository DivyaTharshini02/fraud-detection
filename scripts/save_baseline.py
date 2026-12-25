import shutil
from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_PATH = BASE_DIR / "artifacts" / "fraud_rf_bundle.joblib"
BACKUP_PATH = BASE_DIR / "artifacts" / "fraud_rf_bundle.joblib.bak"

BASELINE_STATS = {
    "proba_mean": 0.2383,
    "proba_std": 0.2267,
    "source": "5-fold CV refined features (fraud_oracle.csv)",
}


def main() -> None:
    if not ARTIFACT_PATH.exists():
        raise FileNotFoundError(f"Bundle not found at {ARTIFACT_PATH}")

    shutil.copy2(ARTIFACT_PATH, BACKUP_PATH)
    bundle = joblib.load(ARTIFACT_PATH)
    bundle["monitoring_baseline"] = BASELINE_STATS
    joblib.dump(bundle, ARTIFACT_PATH)

    verified = joblib.load(ARTIFACT_PATH)
    print("Saved monitoring_baseline:", verified.get("monitoring_baseline"))
    print("Backup created at:", BACKUP_PATH)


if __name__ == "__main__":
    main()
