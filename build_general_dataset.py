import pandas as pd
from pathlib import Path

# ---------------------------------
# CONFIG
# ---------------------------------
RAW_DIR = Path("data/raw")
ELO_FILE = "data/elo_clean.csv"
OUTPUT = "data/general_matches.csv"

WINDOW = 5

# ---------------------------------
# Load Elo data
# ---------------------------------
elo_df = pd.read_csv(ELO_FILE, parse_dates=["date"])
elo_df = elo_df.sort_values(["Team", "date"])

def get_elo(team, date):
    rows = elo_df[(elo_df["Team"] == team) & (elo_df["date"] <= date)]
    if len(rows) == 0:
        return None
    return rows.iloc[-1]["Elo"]

# ---------------------------------
# Load match data (La Liga + UCL)
# ---------------------------------
dfs = []

for f in RAW_DIR.glob("*.csv"):
    if f.name.startswith("SP1"):
        comp = 0  # League
    elif f.name.startswith("CL"):
        comp = 1  # UCL
    else:
        continue

    df = pd.read_csv(f)

    df = df[["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]].dropna()

    # ✅ Robust date parsing (no warnings, mixed formats)
    df["date"] = pd.to_datetime(
        df["Date"],
        format="mixed",     # pandas >= 2.0
        dayfirst=True,
        errors="coerce"
    )

    df["competition"] = comp
    dfs.append(df)

matches = (
    pd.concat(dfs)
    .dropna(subset=["date"])
    .sort_values("date")
    .reset_index(drop=True)
)

# ---------------------------------
# Expand matches → two rows per match
# ---------------------------------
rows = []

for _, r in matches.iterrows():
    date = r["date"]

    # Home team perspective
    rows.append({
        "date": date,
        "team": r["HomeTeam"],
        "opponent": r["AwayTeam"],
        "home": 1,
        "competition": r["competition"],
        "goals_for": r["FTHG"],
        "goals_against": r["FTAG"],
        "points": 3 if r["FTR"] == "H" else (1 if r["FTR"] == "D" else 0),
        "result_label": 2 if r["FTR"] == "H" else (1 if r["FTR"] == "D" else 0)
    })

    # Away team perspective
    rows.append({
        "date": date,
        "team": r["AwayTeam"],
        "opponent": r["HomeTeam"],
        "home": 0,
        "competition": r["competition"],
        "goals_for": r["FTAG"],
        "goals_against": r["FTHG"],
        "points": 3 if r["FTR"] == "A" else (1 if r["FTR"] == "D" else 0),
        "result_label": 2 if r["FTR"] == "A" else (1 if r["FTR"] == "D" else 0)
    })

df = pd.DataFrame(rows).sort_values("date")

# ---------------------------------
# Rolling form (last 5 matches)
# ---------------------------------
df["team_gf_avg_5"] = (
    df.groupby("team")["goals_for"]
    .rolling(WINDOW)
    .mean()
    .reset_index(0, drop=True)
)

df["team_ga_avg_5"] = (
    df.groupby("team")["goals_against"]
    .rolling(WINDOW)
    .mean()
    .reset_index(0, drop=True)
)

df["team_pts_avg_5"] = (
    df.groupby("team")["points"]
    .rolling(WINDOW)
    .mean()
    .reset_index(0, drop=True)
)

df["opp_gf_avg_5"] = (
    df.groupby("opponent")["goals_for"]
    .rolling(WINDOW)
    .mean()
    .reset_index(0, drop=True)
)

df["opp_ga_avg_5"] = (
    df.groupby("opponent")["goals_against"]
    .rolling(WINDOW)
    .mean()
    .reset_index(0, drop=True)
)

df["opp_pts_avg_5"] = (
    df.groupby("opponent")["points"]
    .rolling(WINDOW)
    .mean()
    .reset_index(0, drop=True)
)

df = df.dropna().reset_index(drop=True)

# ---------------------------------
# Attach Elo (time-aware, no leakage)
# ---------------------------------
df["team_elo"] = df.apply(lambda r: get_elo(r["team"], r["date"]), axis=1)
df["opp_elo"] = df.apply(lambda r: get_elo(r["opponent"], r["date"]), axis=1)
df["elo_diff"] = df["team_elo"] - df["opp_elo"]

df = df.dropna().reset_index(drop=True)

# ---------------------------------
# Save final dataset
# ---------------------------------
df.to_csv(OUTPUT, index=False)

print("✅ Saved general dataset →", OUTPUT)
print("Total rows:", len(df))
print(df.head())
