import pandas as pd
from pathlib import Path

# ---------------------------
# CONFIG
# ---------------------------
TEAM = "Barcelona"
RAW_DATA_DIR = Path("data/raw")
OUTPUT_FILE = Path("data/barca_matches_2010_2024.csv")

# ---------------------------
# 1. Load all competition CSVs
# ---------------------------
def load_all_competitions():
    dfs = []

    for file in RAW_DATA_DIR.glob("*.csv"):
        print(f"Loading {file.name}")
        df = pd.read_csv(file)

        # Add competition name from file
        df["competition"] = file.stem

        dfs.append(df)

    if not dfs:
        raise ValueError("No CSV files found in data/raw")

    all_matches = pd.concat(dfs, ignore_index=True)
    return all_matches

# ---------------------------
# 2. Load raw matches
# ---------------------------
matches = load_all_competitions()

# Keep only required columns (Football-Data standard)
required_cols = [
    "Date",
    "HomeTeam",
    "AwayTeam",
    "FTHG",   # Full Time Home Goals
    "FTAG",   # Full Time Away Goals
    "FTR",    # Full Time Result (H/D/A)
    "competition"
]

matches = matches[required_cols].dropna()

print(f"\nTotal matches loaded: {len(matches)}")

# ---------------------------
# 3. Filter Barcelona matches
# ---------------------------
barca_matches = matches[
    (matches["HomeTeam"] == TEAM) |
    (matches["AwayTeam"] == TEAM)
].copy()

print(f"Barcelona matches found: {len(barca_matches)}")

# ---------------------------
# 4. Convert to Barça-centric view
# ---------------------------
def barca_view(row):
    if row["HomeTeam"] == TEAM:
        goals_for = row["FTHG"]
        goals_against = row["FTAG"]
        home = 1
        raw_result = row["FTR"]   # H / D / A
    else:
        goals_for = row["FTAG"]
        goals_against = row["FTHG"]
        home = 0
        raw_result = row["FTR"]

    # Convert to Barça perspective
    if raw_result == "D":
        label = 1
    elif (raw_result == "H" and home == 1) or (raw_result == "A" and home == 0):
        label = 2   # Barça win
    else:
        label = 0   # Barça loss

    return pd.Series({
        "date": pd.to_datetime(row["Date"], dayfirst=True, errors="coerce"),
        "goals_for": goals_for,
        "goals_against": goals_against,
        "home": home,
        "competition": row["competition"],
        "result_label": label
    })

barca_df = barca_matches.apply(barca_view, axis=1)

# ---------------------------
# 5. Sort chronologically (VERY IMPORTANT)
# ---------------------------
barca_df = barca_df.sort_values("date").reset_index(drop=True)

# ---------------------------
# 6. Sanity checks
# ---------------------------
print("\nSample rows:")
print(barca_df.head())
print(barca_df.tail())

print("\nResult distribution (0=Loss, 1=Draw, 2=Win):")
print(barca_df["result_label"].value_counts())

# ---------------------------
# 7. Save clean dataset
# ---------------------------
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
barca_df.to_csv(OUTPUT_FILE, index=False)

print(f"\nSaved clean dataset to: {OUTPUT_FILE}")
