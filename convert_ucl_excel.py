import pandas as pd

INPUT = "data/raw/EloRatings.csv"
OUTPUT = "data/elo_clean.csv"

# -----------------------------
# Load Elo CSV
# -----------------------------
df = pd.read_csv(INPUT)

# -----------------------------
# Normalize columns
# -----------------------------
df.columns = [c.strip().lower() for c in df.columns]

# Expected columns now:
# date, club, country, elo

# -----------------------------
# Clean date (remove time if any)
# -----------------------------
df["date"] = pd.to_datetime(df["date"], errors="coerce")

# -----------------------------
# Rename columns to match pipeline
# -----------------------------
df = df.rename(columns={
    "club": "Team",
    "elo": "Elo"
})

# -----------------------------
# Keep only what we need
# -----------------------------
df = df[["date", "Team", "Elo"]]

# -----------------------------
# Sort (VERY IMPORTANT)
# -----------------------------
df = df.sort_values(["Team", "date"]).reset_index(drop=True)

# -----------------------------
# Save
# -----------------------------
df.to_csv(OUTPUT, index=False)

print("Saved cleaned Elo data →", OUTPUT)
print("Rows:", len(df))
print(df.head())
