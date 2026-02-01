import pandas as pd
import joblib

MODEL_FILE = "models/global_xgb_calibrated.pkl"
DATA_FILE = "data/general_matches.csv"
ELO_FILE = "data/elo_clean.csv"

def load_resources():
    df = pd.read_csv(DATA_FILE, parse_dates=["date"])
    elo_df = pd.read_csv(ELO_FILE, parse_dates=["date"])

    # Derive season from date (same logic as Streamlit)
    df["season"] = df["date"].apply(
        lambda d: d.year if d.month >= 8 else d.year - 1
    )

    model = joblib.load(MODEL_FILE)

    return model, df, elo_df
