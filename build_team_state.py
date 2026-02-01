import pandas as pd
from pathlib import Path

RAW_DIR = Path("data/raw")
WINDOW = 5

dfs = []
for file in RAW_DIR.glob("SP1*.csv"):
    df = pd.read_csv(file)
    df = df[["Date","HomeTeam","AwayTeam","FTHG","FTAG","FTR"]].dropna()
    df["date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    dfs.append(df)

matches = pd.concat(dfs).sort_values("date").reset_index(drop=True)

rows = []
for _, r in matches.iterrows():
    rows.append({
        "date": r["date"],
        "team": r["HomeTeam"],
        "goals_for": r["FTHG"],
        "goals_against": r["FTAG"],
        "home": 1,
        "points": 3 if r["FTR"]=="H" else (1 if r["FTR"]=="D" else 0)
    })
    rows.append({
        "date": r["date"],
        "team": r["AwayTeam"],
        "goals_for": r["FTAG"],
        "goals_against": r["FTHG"],
        "home": 0,
        "points": 3 if r["FTR"]=="A" else (1 if r["FTR"]=="D" else 0)
    })

team_df = pd.DataFrame(rows)

team_df["gf_avg_5"] = team_df.groupby("team")["goals_for"].rolling(WINDOW).mean().reset_index(0,drop=True)
team_df["ga_avg_5"] = team_df.groupby("team")["goals_against"].rolling(WINDOW).mean().reset_index(0,drop=True)
team_df["pts_avg_5"] = team_df.groupby("team")["points"].rolling(WINDOW).mean().reset_index(0,drop=True)

team_df = team_df.dropna()

# Latest state per team
team_state = team_df.sort_values("date").groupby("team").tail(1)

team_state.to_csv("data/team_state.csv", index=False)
print("Saved data/team_state.csv")
