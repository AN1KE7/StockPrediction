# 📈 Stock Price Predictor

LSTM-based stock price prediction with an interactive Dash dashboard. Supports multiple stocks (AAPL, TSLA, MSFT, FB) with historical charts, actual vs predicted overlays, and 7-day forecasting.

---

## Setup & Run

```cmd
python -m venv venv
venv\Scripts\pip install -r requirements.txt
venv\Scripts\python src\train.py
venv\Scripts\python app\app.py
```

Then open **http://localhost:8050** in your browser.
