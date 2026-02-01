import pandas as pd
from pathlib import Path
import os

# ---------------------------
# CONFIG
# ---------------------------
TEAM = "Barcelona"
WINDOW = 5

RAW_DIR = Path("data/raw")
OUTPUT_FILE = Path("data/barca_with_opponent_form.csv")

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

if not dfs:
    raise ValueError("No SP1 CSV files found in data/raw")

matches = pd.concat(dfs, ignore_index=True)
matches = matches.sort_values("date").reset_index(drop=True)

print("Total matches loaded:", len(matches))

# ---------------------------
# 2. Expand to team-level rows
# ---------------------------
rows = []

for _, r in matches.iterrows():
    # Home team
    rows.append({
        "date": r["date"],
        "team": r["HomeTeam"],
        "opponent": r["AwayTeam"],
        "goals_for": r["FTHG"],
        "goals_against": r["FTAG"],
        "home": 1,
        "points": 3 if r["FTR"] == "H" else (1 if r["FTR"] == "D" else 0)
    })

    # Away team
    rows.append({
        "date": r["date"],
        "team": r["AwayTeam"],
        "opponent": r["HomeTeam"],
        "goals_for": r["FTAG"],
        "goals_against": r["FTHG"],
        "home": 0,
        "points": 3 if r["FTR"] == "A" else (1 if r["FTR"] == "D" else 0)
    })

team_df = pd.DataFrame(rows)
team_df = team_df.sort_values("date").reset_index(drop=True)

# ---------------------------
# 3. Rolling form for EVERY team
# ---------------------------
team_df["gf_avg_5"] = (
    team_df.groupby("team")["goals_for"]
    .rolling(WINDOW)
    .mean()
    .reset_index(level=0, drop=True)
)

team_df["ga_avg_5"] = (
    team_df.groupby("team")["goals_against"]
    .rolling(WINDOW)
    .mean()
    .reset_index(level=0, drop=True)
)

team_df["pts_avg_5"] = (
    team_df.groupby("team")["points"]
    .rolling(WINDOW)
    .mean()
    .reset_index(level=0, drop=True)
)

team_df = team_df.dropna().reset_index(drop=True)

# ---------------------------
# 4. Extract Barcelona matches
# ---------------------------
barca_df = team_df[team_df["team"] == TEAM].copy()

# ---------------------------
# 5. Attach TRUE opponent form
# ---------------------------
opp_form = team_df[[
    "date", "team",
    "gf_avg_5", "ga_avg_5", "pts_avg_5"
]].rename(columns={
    "team": "opponent",
    "gf_avg_5": "opp_gf_avg_5",
    "ga_avg_5": "opp_ga_avg_5",
    "pts_avg_5": "opp_pts_avg_5"
})

barca_df = barca_df.merge(
    opp_form,
    on=["date", "opponent"],
    how="left"
)

# ---------------------------
# 6. Relative strength
# ---------------------------
barca_df["pts_diff_5"] = barca_df["pts_avg_5"] - barca_df["opp_pts_avg_5"]

# ---------------------------
# 7. Result label (Barça perspective)
# ---------------------------
def label_result(row):
    if row["goals_for"] > row["goals_against"]:
        return 2  # Win
    elif row["goals_for"] == row["goals_against"]:
        return 1  # Draw
    else:
        return 0  # Loss

barca_df["result_label"] = barca_df.apply(label_result, axis=1)

# ---------------------------
# 8. Final dataset
# ---------------------------
final_cols = [
    "date", "home",
    "gf_avg_5", "ga_avg_5", "pts_avg_5",
    "opp_gf_avg_5", "opp_ga_avg_5", "opp_pts_avg_5",
    "pts_diff_5",
    "result_label"
]

barca_df = barca_df[final_cols].dropna().reset_index(drop=True)

# ---------------------------
# 9. Save
# ---------------------------
os.makedirs("data", exist_ok=True)
barca_df.to_csv(OUTPUT_FILE, index=False)

print("\nSaved:", OUTPUT_FILE)
print("Total Barça samples:", len(barca_df))
print(barca_df.head())
