import pandas as pd
from pathlib import Path
import os
import math

# ---------------------------
# CONFIG
# ---------------------------
TEAM = "Barcelona"
RAW_DIR = Path("data/raw")
OUTPUT_FILE = Path("data/barca_with_elo.csv")

INITIAL_ELO = 1500
K = 20
HOME_ADVANTAGE = 100   # standard football value

# ---------------------------
# 1. Load ALL La Liga seasons
# ---------------------------
dfs = []

for file in RAW_DIR.glob("SP1*.csv"):
    print(f"Loading {file.name}")
    df = pd.read_csv(file)

    df = df[[
        "Date", "HomeTeam", "AwayTeam",
        "FTHG", "FTAG", "FTR"
    ]].dropna()

    df["date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    dfs.append(df)

matches = pd.concat(dfs, ignore_index=True)
matches = matches.sort_values("date").reset_index(drop=True)

print("Total matches:", len(matches))

# ---------------------------
# 2. Elo helpers
# ---------------------------
def expected_score(rating_a, rating_b):
    return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))

def update_elo(rating, expected, actual):
    return rating + K * (actual - expected)

# ---------------------------
# 3. Initialize Elo table
# ---------------------------
teams = pd.unique(matches[["HomeTeam", "AwayTeam"]].values.ravel())
elo = {team: INITIAL_ELO for team in teams}

# ---------------------------
# 4. Process matches chronologically
# ---------------------------
rows = []

for _, r in matches.iterrows():
    home = r["HomeTeam"]
    away = r["AwayTeam"]

    home_elo = elo[home]
    away_elo = elo[away]

    # Expected scores (with home advantage)
    exp_home = expected_score(home_elo + HOME_ADVANTAGE, away_elo)
    exp_away = expected_score(away_elo, home_elo + HOME_ADVANTAGE)

    # Actual result
    if r["FTR"] == "H":
        act_home, act_away = 1, 0
    elif r["FTR"] == "A":
        act_home, act_away = 0, 1
    else:
        act_home, act_away = 0.5, 0.5

    # Save pre-match Elo (IMPORTANT)
    rows.append({
        "date": r["date"],
        "home_team": home,
        "away_team": away,
        "home_elo": home_elo,
        "away_elo": away_elo,
        "home_goals": r["FTHG"],
        "away_goals": r["FTAG"],
        "FTR": r["FTR"]
    })

    # Update Elo
    elo[home] = update_elo(home_elo, exp_home, act_home)
    elo[away] = update_elo(away_elo, exp_away, act_away)

elo_df = pd.DataFrame(rows)

# ---------------------------
# 5. Convert to team perspective
# ---------------------------
team_rows = []

for _, r in elo_df.iterrows():
    # Home team row
    team_rows.append({
        "date": r["date"],
        "team": r["home_team"],
        "opponent": r["away_team"],
        "team_elo": r["home_elo"],
        "opp_elo": r["away_elo"],
        "home": 1,
        "goals_for": r["home_goals"],
        "goals_against": r["away_goals"]
    })

    # Away team row
    team_rows.append({
        "date": r["date"],
        "team": r["away_team"],
        "opponent": r["home_team"],
        "team_elo": r["away_elo"],
        "opp_elo": r["home_elo"],
        "home": 0,
        "goals_for": r["away_goals"],
        "goals_against": r["home_goals"]
    })

team_elo_df = pd.DataFrame(team_rows)

# ---------------------------
# 6. Extract Barcelona matches
# ---------------------------
barca_df = team_elo_df[team_elo_df["team"] == TEAM].copy()

# ---------------------------
# 7. Result label
# ---------------------------
def label_result(row):
    if row["goals_for"] > row["goals_against"]:
        return 2
    elif row["goals_for"] == row["goals_against"]:
        return 1
    else:
        return 0

barca_df["result_label"] = barca_df.apply(label_result, axis=1)

# ---------------------------
# 8. Final features
# ---------------------------
barca_df["elo_diff"] = barca_df["team_elo"] - barca_df["opp_elo"]

final_cols = [
    "date", "home",
    "team_elo", "opp_elo", "elo_diff",
    "result_label"
]

barca_df = barca_df[final_cols].sort_values("date").reset_index(drop=True)

# ---------------------------
# 9. Save
# ---------------------------
os.makedirs("data", exist_ok=True)
barca_df.to_csv(OUTPUT_FILE, index=False)

print("\nSaved:", OUTPUT_FILE)
print("Barça matches:", len(barca_df))
print(barca_df.head())
