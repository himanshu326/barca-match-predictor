from pydantic import BaseModel
from typing import Literal

class PredictRequest(BaseModel):
    team: str
    opponent: str
    home: int  # 1 = home, 0 = away
    competition: Literal["League", "Champions League"]
    date: str  # YYYY-MM-DD

class PredictResponse(BaseModel):
    win: float
    draw: float
    loss: float

class SeasonSimRequest(BaseModel):
    season: int
    simulations: int = 50

class TeamSeasonResult(BaseModel):
    team: str
    avg_points: float
    title_pct: float
    top4_pct: float
    relegation_pct: float

