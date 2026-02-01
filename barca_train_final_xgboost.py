import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix

# ---------------------------
# 1. Load datasets
# ---------------------------
form_df = pd.read_csv(
    "data/barca_with_opponent_form.csv",
    parse_dates=["date"]
)

elo_df = pd.read_csv(
    "data/barca_with_elo.csv",
    parse_dates=["date"]
)

# ---------------------------
# 2. Merge on date + home
# ---------------------------
df = form_df.merge(
    elo_df,
    on=["date", "home", "result_label"],
    how="inner"
)

df = df.sort_values("date").reset_index(drop=True)

print("Merged samples:", len(df))

# ---------------------------
# 3. Feature set
# ---------------------------
FEATURES = [
    # Barça form
    "gf_avg_5",
    "ga_avg_5",
    "pts_avg_5",

    # Opponent form
    "opp_gf_avg_5",
    "opp_ga_avg_5",
    "opp_pts_avg_5",

    # Relative form
    "pts_diff_5",

    # Elo
    "team_elo",
    "opp_elo",
    "elo_diff",

    # Context
    "home"
]

X = df[FEATURES]
y = df["result_label"]

# ---------------------------
# 4. Time-aware split
# ---------------------------
split_date = "2021-07-01"

X_train = X[df["date"] < split_date]
y_train = y[df["date"] < split_date]

X_test = X[df["date"] >= split_date]
y_test = y[df["date"] >= split_date]

print("Train:", len(X_train))
print("Test :", len(X_test))

# ---------------------------
# 5. Final XGBoost model
# ---------------------------
model = XGBClassifier(
    objective="multi:softprob",
    num_class=3,
    n_estimators=400,
    max_depth=4,
    learning_rate=0.04,
    subsample=0.85,
    colsample_bytree=0.85,
    eval_metric="mlogloss",
    random_state=42
)

model.fit(X_train, y_train)

# ---------------------------
# 6. Evaluation
# ---------------------------
y_pred = model.predict(X_test)

print("\nClassification Report:")
print(classification_report(
    y_test, y_pred,
    target_names=["Loss", "Draw", "Win"]
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
