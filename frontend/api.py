import streamlit as st
import requests
import pandas as pd

API_URL = "http://127.0.0.1:8000"

st.title("⚽ Football Match Predictor")
st.caption("Frontend (Streamlit) → Backend (FastAPI)")

# =====================================
# MATCH PREDICTION
# =====================================
st.header("🔮 Match Prediction")
@st.cache_data
def fetch_teams():
    r = requests.get("http://127.0.0.1:8000/teams")
    return r.json()["teams"]

teams = fetch_teams()

team = st.selectbox("Team", teams, index=teams.index("Barcelona") if "Barcelona" in teams else 0)

opponent = st.selectbox(
    "Opponent",
    [t for t in teams if t != team],
    index=0
)

home = st.radio("Venue", ["Home", "Away"])
home_val = 1 if home == "Home" else 0

competition = st.selectbox(
    "Competition",
    ["League", "Champions League"]
)

date = st.date_input("Match date")

if st.button("Predict Match"):
    payload = {
        "team": team,
        "opponent": opponent,
        "home": home_val,
        "competition": competition,
        "date": str(date)
    }

    with st.spinner("Calling prediction API..."):
        r = requests.post(f"{API_URL}/predict", json=payload)

    if r.status_code == 200:
        res = r.json()

        c1, c2, c3 = st.columns(3)
        c1.metric("Loss", f"{res['loss']*100:.1f}%")
        c2.metric("Draw", f"{res['draw']*100:.1f}%")
        c3.metric("Win",  f"{res['win']*100:.1f}%")
    else:
        st.error("Prediction failed")

# =====================================
# SEASON SIMULATION
# =====================================
st.divider()
st.header("🏆 Season Simulation")

season = st.number_input("Season (start year)", min_value=2000, max_value=2030, value=2023)
sims = st.slider("Simulations", 1, 20, 30)

if st.button("Simulate Season"):
    payload = {
        "season": int(season),
        "simulations": int(sims)
    }

    with st.spinner("Simulating season..."):
        r = requests.post(f"{API_URL}/simulate-season", json=payload)

    if r.status_code == 200:
        df = pd.DataFrame(r.json())
        st.dataframe(df)
    else:
        st.error("Simulation failed")
