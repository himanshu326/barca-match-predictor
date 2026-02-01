# ⚽ FC Barcelona Match Prediction Dashboard

An end-to-end football analytics project that predicts **Win / Draw / Loss**
probabilities for FC Barcelona matches using:

- League-wide rolling form
- Elo ratings
- XGBoost classification
- Proper inference-time feature construction
- Interactive Streamlit dashboard

## 📊 Features
- Opponent-aware predictions
- Home/Away context
- Explainable drivers (Elo, form)
- Multi-season La Liga data (2010–2024)

## 🧠 Model
- XGBoost (multiclass)
- Features:
  - Recent form (last 5 matches)
  - Opponent form
  - Elo ratings
  - Home advantage

## 🚀 How to Run

```bash
pip install -r requirements.txt
streamlit run app.py
