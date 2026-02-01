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
# 2. Create points column
# ---------------------------
# Win=3, Draw=1, Loss=0
df["points"] = df["result_label"].map({2: 3, 1: 1, 0: 0})

# ---------------------------
# 3. Rolling form features (last 5 matches)
# ---------------------------
WINDOW = 5

df["gf_avg_5"] = df["goals_for"].rolling(WINDOW).mean()
df["ga_avg_5"] = df["goals_against"].rolling(WINDOW).mean()
df["points_avg_5"] = df["points"].rolling(WINDOW).mean()

# Drop early rows with NaNs
df = df.dropna().reset_index(drop=True)

# ---------------------------
# 4. Feature matrix & target
# ---------------------------
FEATURES = [
    "gf_avg_5",
    "ga_avg_5",
    "points_avg_5",
    "home"
]

X = df[FEATURES]
y = df["result_label"]

# ---------------------------
# 5. Time-aware split
# ---------------------------
split_date = "2021-07-01"

X_train = X[df["date"] < split_date]
y_train = y[df["date"] < split_date]

X_test = X[df["date"] >= split_date]
y_test = y[df["date"] >= split_date]

print("Train samples:", len(X_train))
print("Test samples:", len(X_test))

# ---------------------------
# 6. Train baseline model
# ---------------------------
model = LogisticRegression(
    max_iter=1000
)

model.fit(X_train, y_train)

# ---------------------------
# 7. Evaluation
# ---------------------------
y_pred = model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Loss", "Draw", "Win"]))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
