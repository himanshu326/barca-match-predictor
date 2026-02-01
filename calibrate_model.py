import pandas as pd
import joblib
from sklearn.calibration import CalibratedClassifierCV
from pathlib import Path

# =====================================
# CONFIG
# =====================================
DATA_FILE = "data/general_matches.csv"
BASE_MODEL_FILE = "models/global_xgb.pkl"
CAL_MODEL_FILE = "models/global_xgb_calibrated.pkl"

FEATURES = [
    "team_gf_avg_5",
    "team_ga_avg_5",
    "team_pts_avg_5",
    "opp_gf_avg_5",
    "opp_ga_avg_5",
    "opp_pts_avg_5",
    "elo_diff",
    "home",
    "competition"
]

TARGET = "result_label"

# =====================================
# Load data
# =====================================
df = pd.read_csv(DATA_FILE, parse_dates=["date"])
df = df.sort_values("date")

X = df[FEATURES]
y = df[TARGET]

# -------------------------------------
# Time-aware train split (80%)
# -------------------------------------
split_date = df["date"].quantile(0.80)

X_train = X[df["date"] <= split_date]
y_train = y[df["date"] <= split_date]

# =====================================
# Load base model
# =====================================
base_model = joblib.load(BASE_MODEL_FILE)

# =====================================
# Calibrate (modern sklearn way)
# =====================================
calibrated_model = CalibratedClassifierCV(
    estimator=base_model,
    method="sigmoid",
    cv=5   # ✅ REQUIRED in new sklearn
)

calibrated_model.fit(X_train, y_train)

# =====================================
# Save calibrated model
# =====================================
Path("models").mkdir(exist_ok=True)
joblib.dump(calibrated_model, CAL_MODEL_FILE)

print("✅ Calibrated model saved →", CAL_MODEL_FILE)
