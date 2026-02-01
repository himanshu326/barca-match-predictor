import pandas as pd

COMPETITION_CODE = {
    "League": 0,
    "Champions League": 1
}

def latest_form(df, team, before_date):
    rows = df[(df["team"] == team) & (df["date"] < before_date)].sort_values("date")
    if len(rows) < 5:
        return None
    r = rows.iloc[-1]
    return r["team_gf_avg_5"], r["team_ga_avg_5"], r["team_pts_avg_5"]

def latest_elo(elo_df, team, before_date):
    rows = elo_df[(elo_df["Team"] == team) & (elo_df["date"] <= before_date)]
    if len(rows) == 0:
        return None
    return rows.sort_values("date").iloc[-1]["Elo"]

def predict_match(model, df, elo_df, payload):
    date = pd.to_datetime(payload.date)

    t_form = latest_form(df, payload.team, date)
    o_form = latest_form(df, payload.opponent, date)

    if t_form is None or o_form is None:
        raise ValueError("Not enough historical data")

    tgf, tga, tpts = t_form
    ogf, oga, opts = o_form

    t_elo = latest_elo(elo_df, payload.team, date)
    o_elo = latest_elo(elo_df, payload.opponent, date)

    if t_elo is None or o_elo is None:
        raise ValueError("Missing Elo rating")

    X = pd.DataFrame([{
        "team_gf_avg_5": tgf,
        "team_ga_avg_5": tga,
        "team_pts_avg_5": tpts,
        "opp_gf_avg_5": ogf,
        "opp_ga_avg_5": oga,
        "opp_pts_avg_5": opts,
        "elo_diff": t_elo - o_elo,
        "home": payload.home,
        "competition": COMPETITION_CODE[payload.competition]
    }])

    probs = model.predict_proba(X)[0]

    return {
        "loss": float(probs[0]),
        "draw": float(probs[1]),
        "win":  float(probs[2])
    }
