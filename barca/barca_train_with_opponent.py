import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

# ---------------------------
# 1. Load clean Barça dataset
# ---------------------------
df = pd.read_csv("data/barca_matches_2010_2024.csv", parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

# ---------------------------
# 2. Create points
# ---------------------------
df["points"] = df["result_label"].map({2: 3, 1: 1, 0: 0})

# ---------------------------
# 3. Rolling Barça form (last 5)
# ---------------------------
WINDOW = 20

df["barca_gf_avg_5"] = df["goals_for"].rolling(WINDOW).mean()
df["barca_ga_avg_5"] = df["goals_against"].rolling(WINDOW).mean()
df["barca_pts_avg_5"] = df["points"].rolling(WINDOW).mean()

# ---------------------------
# 4. Build opponent history table
# ---------------------------
# We reconstruct opponent results from Barça matches

opp_rows = []

for i, row in df.iterrows():
    opp_rows.append({
        "date": row["date"],
        "team": "OPP",
        "goals_for": row["goals_against"],
        "goals_against": row["goals_for"],
        "points": 3 if row["result_label"] == 0 else (1 if row["result_label"] == 1 else 0)
    })

opp_df = pd.DataFrame(opp_rows)

# Rolling opponent form
opp_df["opp_gf_avg_5"] = opp_df["goals_for"].rolling(WINDOW).mean()
opp_df["opp_ga_avg_5"] = opp_df["goals_against"].rolling(WINDOW).mean()
opp_df["opp_pts_avg_5"] = opp_df["points"].rolling(WINDOW).mean()

# Merge back
df = pd.concat([df, opp_df[["opp_gf_avg_5", "opp_ga_avg_5", "opp_pts_avg_5"]]], axis=1)

# ---------------------------
# 5. Relative strength
# ---------------------------
df["pts_diff_5"] = df["barca_pts_avg_5"] - df["opp_pts_avg_5"]

# ---------------------------
# 6. Drop NaNs (early matches)
# ---------------------------
df = df.dropna().reset_index(drop=True)

# ---------------------------
# 7. Feature matrix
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
# 9. Train Logistic Regression
# ---------------------------
model = LogisticRegression(max_iter=2000)
model.fit(X_train, y_train)

# ---------------------------
# 10. Evaluation
# ---------------------------
y_pred = model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Loss", "Draw", "Win"]))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
