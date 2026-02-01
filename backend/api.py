from fastapi import FastAPI
from backend.schemas import PredictRequest, PredictResponse
from backend.predictor import predict_match
from backend.season_sim import simulate_season
from backend.schemas import SeasonSimRequest


from backend.model_loader import load_resources

app = FastAPI(
    title="Football Match Prediction API",
    version="1.0"
)

# Load everything once at startup
model, df, elo_df = load_resources()

@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "rows_loaded": len(df)
    }



@app.get("/teams")
def get_teams():
    teams = sorted(df["team"].unique().tolist())
    return {"teams": teams}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    try:
        result = predict_match(model, df, elo_df, payload)
        return result
    except ValueError as e:
        return {
            "loss": 0.0,
            "draw": 0.0,
            "win": 0.0
        }   

@app.post("/simulate-season")
def simulate_season_api(payload: SeasonSimRequest):
    sim_df = simulate_season(
        model=model,
        df=df,
        elo_df=elo_df,
        season_year=payload.season,
        n_sims=min(payload.simulations, 50)  # hard cap
    )

    summary = []
    teams = sim_df.columns
    n_teams = len(teams)

    ranks = sim_df.rank(axis=1, ascending=False)

    for team in teams:
        pts = sim_df[team]
        summary.append({
            "team": team,
            "avg_points": round(pts.mean(), 1),
            "title_pct": round((ranks[team] == 1).mean() * 100, 1),
            "top4_pct": round((ranks[team] <= 4).mean() * 100, 1),
            "relegation_pct": round((ranks[team] > n_teams - 3).mean() * 100, 1)
        })

    return sorted(summary, key=lambda x: x["avg_points"], reverse=True)


@app.get("/")
def root():
    return {
        "message": "Football Prediction API is running",
        "health": "/health",
        "docs": "/docs"
    }
