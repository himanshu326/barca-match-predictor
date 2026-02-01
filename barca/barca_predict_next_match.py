import pandas as pd
from xgboost import XGBClassifier

OPPONENT = "Real Madrid"
HOME = 0

# Load datasets
team_state = pd.read_csv("data/team_state.csv")
barca_state = team_state[team_state["team"]=="Barcelona"].iloc[0]
opp_state = team_state[team_state["team"]==OPPONENT].iloc[0]

train_df = pd.read_csv("data/barca_with_opponent_form.csv")
elo_df = pd.read_csv("data/barca_with_elo.csv")

df = train_df.merge(
    elo_df, on=["date","home","result_label"], how="inner"
)

FEATURES = [
    "gf_avg_5","ga_avg_5","pts_avg_5",
    "opp_gf_avg_5","opp_ga_avg_5","opp_pts_avg_5",
    "pts_diff_5",
    "team_elo","opp_elo","elo_diff",
    "home"
]

X = df[FEATURES]
y = df["result_label"]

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

model.fit(X,y)

# Build REAL inference row
next_match = pd.DataFrame([{
    "gf_avg_5": barca_state["gf_avg_5"],
    "ga_avg_5": barca_state["ga_avg_5"],
    "pts_avg_5": barca_state["pts_avg_5"],
    "opp_gf_avg_5": opp_state["gf_avg_5"],
    "opp_ga_avg_5": opp_state["ga_avg_5"],
    "opp_pts_avg_5": opp_state["pts_avg_5"],
    "pts_diff_5": barca_state["pts_avg_5"] - opp_state["pts_avg_5"],
    "team_elo": elo_df.iloc[-1]["team_elo"],
    "opp_elo": elo_df.iloc[-1]["opp_elo"],
    "elo_diff": elo_df.iloc[-1]["team_elo"] - elo_df.iloc[-1]["opp_elo"],
    "home": HOME
}])

probs = model.predict_proba(next_match)[0]

print("\n🔮 Barça vs", OPPONENT)
print("Win :", f"{probs[2]:.2%}")
print("Draw:", f"{probs[1]:.2%}")
print("Loss:", f"{probs[0]:.2%}")
