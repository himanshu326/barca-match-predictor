import pandas as pd
import xgboost as xgb
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import joblib
from pathlib import Path

# =====================================
# CONFIG
# =====================================
DATA_FILE = "data/general_matches.csv"
MODEL_FILE = "models/global_xgb.pkl"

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

Path("models").mkdir(exist_ok=True)

# =====================================
# Load data
# =====================================
df = pd.read_csv(DATA_FILE, parse_dates=["date"])
df = df.sort_values("date")

X = df[FEATURES]
y = df[TARGET]

# =====================================
# Time-aware split (80 / 20)
# =====================================
split_date = df["date"].quantile(0.80)

X_train = X[df["date"] <= split_date]
y_train = y[df["date"] <= split_date]

X_test = X[df["date"] > split_date]
y_test = y[df["date"] > split_date]

print("Train samples:", len(X_train))
print("Test samples :", len(X_test))

# =====================================
# Train XGBoost
# =====================================
model = xgb.XGBClassifier(
    objective="multi:softprob",
    num_class=3,
    n_estimators=400,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.9,
    eval_metric="mlogloss",
    random_state=42
)

model.fit(X_train, y_train)

# =====================================
# Evaluation
# =====================================
y_pred = model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Loss", "Draw", "Win"]))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# =====================================
# Save model
# =====================================
joblib.dump(model, MODEL_FILE)
print(f"\n✅ Model saved to {MODEL_FILE}")
