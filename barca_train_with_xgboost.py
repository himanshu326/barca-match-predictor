import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix

# ---------------------------
# 1. Load dataset
# ---------------------------
df = pd.read_csv("data/barca_matches_2010_2024.csv", parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

# ---------------------------
# 2. Points
# ---------------------------
df["points"] = df["result_label"].map({2: 3, 1: 1, 0: 0})

# ---------------------------
# 3. Rolling Barça form
# ---------------------------
WINDOW = 20

df["barca_gf_avg_5"] = df["goals_for"].rolling(WINDOW).mean()
df["barca_ga_avg_5"] = df["goals_against"].rolling(WINDOW).mean()
df["barca_pts_avg_5"] = df["points"].rolling(WINDOW).mean()

# ---------------------------
# 4. Opponent form (from Barça view)
# ---------------------------
opp_rows = []

for _, row in df.iterrows():
    opp_rows.append({
        "goals_for": row["goals_against"],
        "goals_against": row["goals_for"],
        "points": 3 if row["result_label"] == 0 else (1 if row["result_label"] == 1 else 0)
    })

opp_df = pd.DataFrame(opp_rows)

opp_df["opp_gf_avg_5"] = opp_df["goals_for"].rolling(WINDOW).mean()
opp_df["opp_ga_avg_5"] = opp_df["goals_against"].rolling(WINDOW).mean()
opp_df["opp_pts_avg_5"] = opp_df["points"].rolling(WINDOW).mean()

df = pd.concat([df, opp_df[["opp_gf_avg_5", "opp_ga_avg_5", "opp_pts_avg_5"]]], axis=1)

# ---------------------------
# 5. Relative strength
# ---------------------------
df["pts_diff_5"] = df["barca_pts_avg_5"] - df["opp_pts_avg_5"]

# ---------------------------
# 6. Drop NaNs
# ---------------------------
df = df.dropna().reset_index(drop=True)

# ---------------------------
# 7. Features & target
# ---------------------------
FEATURES = [
    "barca_gf_avg_5",
    "barca_ga_avg_5",
    "barca_pts_avg_5",
    "opp_gf_avg_5",
    "opp_ga_avg_5",
    "opp_pts_avg_5",
    "pts_diff_5",
    "home"
]

X = df[FEATURES]
y = df["result_label"]

# ---------------------------
# 8. Time-aware split
# ---------------------------
split_date = "2021-07-01"

X_train = X[df["date"] < split_date]
y_train = y[df["date"] < split_date]

X_test = X[df["date"] >= split_date]
y_test = y[df["date"] >= split_date]

print("Train samples:", len(X_train))
print("Test samples:", len(X_test))

# ---------------------------
# 9. XGBoost model
# ---------------------------
model = XGBClassifier(
    objective="multi:softmax",
    num_class=3,
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="mlogloss",
    random_state=42
)

model.fit(X_train, y_train)

# ---------------------------
# 10. Evaluation
# ---------------------------
y_pred = model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Loss", "Draw", "Win"]))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

import matplotlib.pyplot as plt
import pandas as pd

# ---------------------------
# 11. Feature importance
# ---------------------------
importance = model.feature_importances_

fi = pd.DataFrame({
    "feature": FEATURES,
    "importance": importance
}).sort_values("importance", ascending=False)

print("\nFeature Importance:")
print(fi)

# Plot
plt.figure(figsize=(8, 5))
plt.barh(fi["feature"], fi["importance"])
plt.gca().invert_yaxis()
plt.title("XGBoost Feature Importance (Barça Model)")
plt.xlabel("Importance")
plt.show()

