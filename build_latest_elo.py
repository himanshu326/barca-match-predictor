import pandas as pd
from pathlib import Path

RAW_DIR = Path("data/raw")
INITIAL_ELO = 1500
K = 20
HOME_ADV = 100

# Load all seasons
dfs = []
for f in RAW_DIR.glob("SP1*.csv"):
    df = pd.read_csv(f)
    df = df[["Date","HomeTeam","AwayTeam","FTHG","FTAG","FTR"]].dropna()
    df["date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    dfs.append(df)

matches = pd.concat(dfs).sort_values("date").reset_index(drop=True)

# Elo helpers
def expected(r1, r2):
    return 1 / (1 + 10 ** ((r2 - r1) / 400))

elo = {team: INITIAL_ELO for team in pd.unique(matches[["HomeTeam","AwayTeam"]].values.ravel())}

# Process matches
for _, r in matches.iterrows():
    h, a = r["HomeTeam"], r["AwayTeam"]
    eh = expected(elo[h] + HOME_ADV, elo[a])
    ea = expected(elo[a], elo[h] + HOME_ADV)

    if r["FTR"] == "H":
        sh, sa = 1, 0
    elif r["FTR"] == "A":
        sh, sa = 0, 1
    else:
        sh = sa = 0.5

    elo[h] += K * (sh - eh)
    elo[a] += K * (sa - ea)

# Save latest Elo per team
elo_df = pd.DataFrame({
    "team": list(elo.keys()),
    "team_elo": list(elo.values())
})

elo_df.to_csv("data/team_elo_latest.csv", index=False)
print("Saved data/team_elo_latest.csv")
