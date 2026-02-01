import pandas as pd
import numpy as np
from xgboost import XGBClassifier

# ---------------------------
# CONFIG
# ---------------------------
OPPONENT = "Real Madrid"   # change this
HOME = 1                  # 1 = home, 0 = away
WINDOW = 10

# ---------------------------
# 1. Load data
# ---------------------------
df = pd.read_csv("data/barca_matches_2010_2024.csv", parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

df["points"] = df["result_label"].map({2: 3, 1: 1, 0: 0})

# ---------------------------
# 2. Rebuild features (same as training)
# ---------------------------
df["barca_gf_avg_5"] = df["goals_for"].rolling(WINDOW).mean()
df["barca_ga_avg_5"] = df["goals_against"].rolling(WINDOW).mean()
df["barca_pts_avg_5"] = df["points"].rolling(WINDOW).mean()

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
df["pts_diff_5"] = df["barca_pts_avg_5"] - df["opp_pts_avg_5"]
df = df.dropna().reset_index(drop=True)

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

# ---------------------------
# 3. Load & train model (same params)
# ---------------------------
X = df[FEATURES]
y = df["result_label"]

model = XGBClassifier(
    objective="multi:softprob",
    num_class=3,
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="mlogloss",
    random_state=42
)

model.fit(X, y)

# ---------------------------
# 4. Build next-match feature vector
# ---------------------------
latest = df.iloc[-1]

next_match = pd.DataFrame([{
    "barca_gf_avg_5": latest["barca_gf_avg_5"],
    "barca_ga_avg_5": latest["barca_ga_avg_5"],
    "barca_pts_avg_5": latest["barca_pts_avg_5"],
    "opp_gf_avg_5": latest["opp_gf_avg_5"],
    "opp_ga_avg_5": latest["opp_ga_avg_5"],
    "opp_pts_avg_5": latest["opp_pts_avg_5"],
    "pts_diff_5": latest["pts_diff_5"],
    "home": HOME
}])

# ---------------------------
# 5. Predict probabilities
# ---------------------------
probs = model.predict_proba(next_match)[0]

print("\n🔮 Next Match Prediction")
print("------------------------")
print(f"Opponent: {OPPONENT}")
print(f"Home: {'Yes' if HOME == 1 else 'No'}")

print(f"\nWin  Probability: {probs[2]:.2%}")
print(f"Draw Probability: {probs[1]:.2%}")
print(f"Loss Probability: {probs[0]:.2%}")
