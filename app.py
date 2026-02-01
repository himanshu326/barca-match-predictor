import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from xgboost import XGBClassifier

# -------------------------------------------------
# Page config
# -------------------------------------------------
st.set_page_config(
    page_title="FC Barcelona Match Predictor",
    layout="wide"
)

# -------------------------------------------------
# Load data (cached)
# -------------------------------------------------
@st.cache_data
def load_data():
    team_state = pd.read_csv("data/team_state.csv")
    elo_latest = pd.read_csv("data/team_elo_latest.csv")

    form_df = pd.read_csv(
        "data/barca_with_opponent_form.csv",
        parse_dates=["date"]
    )
    elo_hist = pd.read_csv(
        "data/barca_with_elo.csv",
        parse_dates=["date"]
    )

    # Merge training dataset
    train_df = form_df.merge(
        elo_hist,
        on=["date", "home", "result_label"],
        how="inner"
    ).sort_values("date")

    return team_state, elo_latest, train_df

team_state, elo_latest, train_df = load_data()

# -------------------------------------------------
# Train model (cached)
# -------------------------------------------------
@st.cache_resource
def train_model(df):
    FEATURES = [
        "gf_avg_5", "ga_avg_5", "pts_avg_5",
        "opp_gf_avg_5", "opp_ga_avg_5", "opp_pts_avg_5",
        "pts_diff_5",
        "team_elo", "opp_elo", "elo_diff",
        "home"
    ]

    X = df[FEATURES]
    y = df["result_label"]

    model = XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        n_estimators=400,
        max_depth=4,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="mlogloss",
        random_state=42
    )

    model.fit(X, y)
    return model, FEATURES

model, FEATURES = train_model(train_df)

# -------------------------------------------------
# Sidebar controls
# -------------------------------------------------
st.sidebar.title("Match Setup")

teams = sorted(team_state["team"].unique())
teams.remove("Barcelona")

opponent = st.sidebar.selectbox("Opponent", teams)
venue = st.sidebar.radio("Venue", ["Home", "Away"])
HOME = 1 if venue == "Home" else 0

# -------------------------------------------------
# Build inference row (THIS IS THE IMPORTANT PART)
# -------------------------------------------------
barca_form = team_state[team_state["team"] == "Barcelona"].iloc[0]
opp_form = team_state[team_state["team"] == opponent].iloc[0]

barca_elo = elo_latest[elo_latest["team"] == "Barcelona"]["team_elo"].values[0]
opp_elo = elo_latest[elo_latest["team"] == opponent]["team_elo"].values[0]

next_match = pd.DataFrame([{
    "gf_avg_5": barca_form["gf_avg_5"],
    "ga_avg_5": barca_form["ga_avg_5"],
    "pts_avg_5": barca_form["pts_avg_5"],

    "opp_gf_avg_5": opp_form["gf_avg_5"],
    "opp_ga_avg_5": opp_form["ga_avg_5"],
    "opp_pts_avg_5": opp_form["pts_avg_5"],

    "pts_diff_5": barca_form["pts_avg_5"] - opp_form["pts_avg_5"],

    "team_elo": barca_elo,
    "opp_elo": opp_elo,
    "elo_diff": barca_elo - opp_elo,

    "home": HOME
}])

# -------------------------------------------------
# Predict
# -------------------------------------------------
probs = model.predict_proba(next_match)[0]

# -------------------------------------------------
# UI
# -------------------------------------------------
st.title("🔵🔴 FC Barcelona Match Predictor")

st.subheader(f"Barcelona vs {opponent} ({venue})")

c1, c2, c3 = st.columns(3)
c1.metric("Win Probability", f"{probs[2]*100:.1f}%")
c2.metric("Draw Probability", f"{probs[1]*100:.1f}%")
c3.metric("Loss Probability", f"{probs[0]*100:.1f}%")

# -------------------------------------------------
# Probability bar chart
# -------------------------------------------------
fig, ax = plt.subplots()
ax.bar(["Loss", "Draw", "Win"], probs)
ax.set_ylim(0, 1)
ax.set_ylabel("Probability")
ax.set_title("Match Outcome Probabilities")
st.pyplot(fig)

# -------------------------------------------------
# Key drivers
# -------------------------------------------------
st.subheader("Key Drivers")

st.write(f"**Elo Difference:** {barca_elo - opp_elo:.1f}")
st.write(f"**Form Difference (last 5 matches):** {barca_form['pts_avg_5'] - opp_form['pts_avg_5']:.2f}")
st.write(f"**Home Advantage:** {'Yes' if HOME == 1 else 'No'}")
