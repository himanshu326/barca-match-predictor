import pandas as pd
import numpy as np

def simulate_season(model, df, elo_df, season_year, n_sims=50):
    # League only
    season_df = df[
        (df["season"] == season_year) &
        (df["competition"] == 0)
    ].copy()

    teams = sorted(season_df["team"].unique())
    fixtures = season_df.sort_values("date")

    all_sims = []

    for _ in range(n_sims):
        points = {t: 0 for t in teams}

        for _, row in fixtures.iterrows():
            team = row["team"]
            opp = row["opponent"]
            date = row["date"]
            home = row["home"]

            # rolling form
            t_hist = df[(df["team"] == team) & (df["date"] < date)].tail(5)
            o_hist = df[(df["team"] == opp) & (df["date"] < date)].tail(5)

            if len(t_hist) < 5 or len(o_hist) < 5:
                continue

            t = t_hist.iloc[-1]
            o = o_hist.iloc[-1]

            t_elo = elo_df[(elo_df["Team"] == team) & (elo_df["date"] <= date)]
            o_elo = elo_df[(elo_df["Team"] == opp) & (elo_df["date"] <= date)]
            if len(t_elo) == 0 or len(o_elo) == 0:
                continue

            X = pd.DataFrame([{
                "team_gf_avg_5": t["team_gf_avg_5"],
                "team_ga_avg_5": t["team_ga_avg_5"],
                "team_pts_avg_5": t["team_pts_avg_5"],
                "opp_gf_avg_5": o["team_gf_avg_5"],
                "opp_ga_avg_5": o["team_ga_avg_5"],
                "opp_pts_avg_5": o["team_pts_avg_5"],
                "elo_diff": t_elo.iloc[-1]["Elo"] - o_elo.iloc[-1]["Elo"],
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

        all_sims.append(points)

    return pd.DataFrame(all_sims)
