import streamlit as st
import pandas as pd
import joblib
import numpy as np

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
    "League": 0,
    "Champions League": 1
}

# =====================================
# LOAD DATA & MODEL
# =====================================
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_FILE, parse_dates=["date"])
    elo = pd.read_csv(ELO_FILE, parse_dates=["date"])
    return df, elo

@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)

df, elo_df = load_data()

df["season"] = df["date"].apply(
    lambda d: d.year if d.month >= 8 else d.year - 1
)

model = load_model()


# =====================================
# HELPERS
# =====================================
def latest_form(team, before_date):
    rows = df[(df["team"] == team) & (df["date"] < before_date)].sort_values("date")
    if len(rows) < 5:
        return None
    r = rows.iloc[-1]
    return r["team_gf_avg_5"], r["team_ga_avg_5"], r["team_pts_avg_5"]

def latest_elo(team, before_date):
    rows = elo_df[(elo_df["Team"] == team) & (elo_df["date"] <= before_date)]
    if len(rows) == 0:
        return None
    return rows.sort_values("date").iloc[-1]["Elo"]

def simulate_match(probs, n=1000):
    outcomes = np.random.choice(["Loss", "Draw", "Win"], size=n, p=probs)
    return {
        "Loss": (outcomes == "Loss").mean(),
        "Draw": (outcomes == "Draw").mean(),
        "Win":  (outcomes == "Win").mean()
    }

# =====================================
# SEASON SIMULATION
# =====================================
def simulate_season(model, df, elo_df, season_year, n_sims=1000):
    season_df = df[
        (df["season"] == season_year) &
        (df["competition"] == 0)
    ].copy()

    teams = sorted(season_df["team"].unique())
    future_matches = season_df.sort_values("date")

    simulations = []

    for _ in range(n_sims):
        points = {t: 0 for t in teams}

        for _, row in future_matches.iterrows():
            team = row["team"]
            opp = row["opponent"]
            date = row["date"]
            home = row["home"]

            t_form = latest_form(team, date)
            o_form = latest_form(opp, date)
            if t_form is None or o_form is None:
                continue

            tgf, tga, tpts = t_form
            ogf, oga, opts = o_form

            t_elo = latest_elo(team, date)
            o_elo = latest_elo(opp, date)
            if t_elo is None or o_elo is None:
                continue

            X = pd.DataFrame([{
                "team_gf_avg_5": tgf,
                "team_ga_avg_5": tga,
                "team_pts_avg_5": tpts,
                "opp_gf_avg_5": ogf,
                "opp_ga_avg_5": oga,
                "opp_pts_avg_5": opts,
                "elo_diff": t_elo - o_elo,
                "home": home,
                "competition": 0
            }])

            probs = model.predict_proba(X)[0]
            outcome = np.random.choice(["Loss", "Draw", "Win"], p=probs)

            if outcome == "Win":
                points[team] += 3
            elif outcome == "Draw":
                points[team] += 1
                points[opp] += 1
            else:
                points[opp] += 3

        simulations.append(points)

    return pd.DataFrame(simulations)

def summarize_season(sim_df):
    summary = []
    n_teams = len(sim_df.columns)

    for team in sim_df.columns:
        pts = sim_df[team]
        ranks = sim_df.rank(axis=1, ascending=False)

        summary.append({
            "Team": team,
            "Avg Points": round(pts.mean(), 1),
            "Title %": round((ranks[team] == 1).mean() * 100, 1),
            "Top 4 %": round((ranks[team] <= 4).mean() * 100, 1),
            "Relegation %": round((ranks[team] > n_teams - 3).mean() * 100, 1)
        })

    return pd.DataFrame(summary).sort_values("Avg Points", ascending=False)

# =====================================
# UI
# =====================================
st.title("⚽ Football Match Predictor")
st.caption("League & Champions League | Calibrated ML")

st.sidebar.header("Match Setup")

competition = st.sidebar.selectbox("Competition", list(COMPETITION_CODE.keys()))
teams = sorted(df["team"].unique())

team = st.sidebar.selectbox("Team", teams)
opponent = st.sidebar.selectbox("Opponent", [t for t in teams if t != team])
venue = st.sidebar.radio("Venue", ["Home", "Away"])
home = 1 if venue == "Home" else 0

match_date = st.sidebar.date_input("Match Date", df["date"].max().date())
match_date = pd.to_datetime(match_date)

st.sidebar.markdown("### 💰 Bookmaker Odds (Optional)")
odd_win  = st.sidebar.number_input("Win odds",  min_value=1.01, value=2.0)
odd_draw = st.sidebar.number_input("Draw odds", min_value=1.01, value=3.5)
odd_loss = st.sidebar.number_input("Loss odds", min_value=1.01, value=3.0)

if st.sidebar.button("Predict"):
    st.info("🔍 Running prediction...")
    with st.spinner("Calculating prediction..."):

        t_form = latest_form(team, match_date)
        o_form = latest_form(opponent, match_date)

        if t_form and o_form:
            tgf, tga, tpts = t_form
            ogf, oga, opts = o_form
            t_elo = latest_elo(team, match_date)
            o_elo = latest_elo(opponent, match_date)

            if t_elo and o_elo:
                X = pd.DataFrame([{
                    "team_gf_avg_5": tgf,
                    "team_ga_avg_5": tga,
                    "team_pts_avg_5": tpts,
                    "opp_gf_avg_5": ogf,
                    "opp_ga_avg_5": oga,
                    "opp_pts_avg_5": opts,
                    "elo_diff": t_elo - o_elo,
                    "home": home,
                    "competition": COMPETITION_CODE[competition]
                }])

                probs = model.predict_proba(X)[0]
                st.success("✅ Prediction completed")

                c1, c2, c3 = st.columns(3)
                c1.metric("Loss", f"{probs[0]*100:.1f}%")
                c2.metric("Draw", f"{probs[1]*100:.1f}%")
                c3.metric("Win",  f"{probs[2]*100:.1f}%")

                sim = simulate_match(probs)
                st.write("### 🔁 Match Simulation")
                st.write(sim)

                st.write("### 📉 Model vs Bookmaker")
                st.write(f"Win edge: {probs[2] - (1/odd_win):.2f}")

# =====================================
# SEASON SIMULATION UI
# =====================================
st.divider()
st.header("🏆 Season Simulation")

season_year = st.selectbox("Season", sorted(df["season"].unique(), reverse=True))
sim_runs = st.slider("Number of simulations", min_value=1,max_value=50,value = 30 ,step=5)

if st.button("Simulate Season"):
    with st.spinner("Simulating season..."):
        sim_df = simulate_season(model, df, elo_df, season_year, sim_runs)
        summary = summarize_season(sim_df)
        st.dataframe(summary)
