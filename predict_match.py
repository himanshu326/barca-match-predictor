import pandas as pd
import joblib
from datetime import datetime

# =====================================
# CONFIG
# =====================================
MODEL_FILE = "models/global_xgb_calibrated.pkl"
DATA_FILE = "data/general_matches.csv"
ELO_FILE = "data/elo_clean.csv"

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

COMPETITION_CODE = {
    "league": 0,
    "ucl": 1
}

# =====================================
# Load resources
# =====================================
model = joblib.load(MODEL_FILE)
df = pd.read_csv(DATA_FILE, parse_dates=["date"])
elo_df = pd.read_csv(ELO_FILE, parse_dates=["date"])

# =====================================
# Helper functions
# =====================================
def latest_form(team, before_date):
    rows = df[(df["team"] == team) & (df["date"] < before_date)].sort_values("date")
    if len(rows) < 5:
        raise ValueError(f"Not enough history for {team}")
    last = rows.iloc[-1]
    return (
        last["team_gf_avg_5"],
        last["team_ga_avg_5"],
        last["team_pts_avg_5"]
    )

def latest_elo(team, before_date):
    rows = elo_df[(elo_df["Team"] == team) & (elo_df["date"] <= before_date)]
    if len(rows) == 0:
        raise ValueError(f"No Elo found for {team}")
    return rows.sort_values("date").iloc[-1]["Elo"]

# =====================================
# USER INPUT (EDIT HERE)
# =====================================
TEAM = "Barcelona"
OPPONENT = "Real Madrid"
MATCH_DATE = "2024-10-28"   # YYYY-MM-DD
HOME = 1                    # 1 = home, 0 = away
COMPETITION = "league"      # league / ucl

# =====================================
# Build feature row
# =====================================
match_date = pd.to_datetime(MATCH_DATE)

tgf, tga, tpts = latest_form(TEAM, match_date)
ogf, oga, opts = latest_form(OPPONENT, match_date)

team_elo = latest_elo(TEAM, match_date)
opp_elo = latest_elo(OPPONENT, match_date)

row = pd.DataFrame([{
    "team_gf_avg_5": tgf,
    "team_ga_avg_5": tga,
    "team_pts_avg_5": tpts,
    "opp_gf_avg_5": ogf,
    "opp_ga_avg_5": oga,
    "opp_pts_avg_5": opts,
    "elo_diff": team_elo - opp_elo,
    "home": HOME,
    "competition": COMPETITION_CODE[COMPETITION]
}])

# =====================================
# Predict
# =====================================
probs = model.predict_proba(row)[0]

print("\n🔮 Match Prediction")
print("----------------------------")
print(f"Team       : {TEAM}")
print(f"Opponent   : {OPPONENT}")
print(f"Competition: {COMPETITION.upper()}")
print(f"Venue      : {'Home' if HOME == 1 else 'Away'}\n")

print(f"Win  Probability : {probs[2]*100:.2f}%")
print(f"Draw Probability: {probs[1]*100:.2f}%")
print(f"Loss Probability: {probs[0]*100:.2f}%")
