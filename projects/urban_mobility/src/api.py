"""Small local API for viewing saved taxi demand forecasts."""

from datetime import date
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException


PROJECT_DIR = Path(__file__).resolve().parents[1]
FORECAST_FILE = PROJECT_DIR / "reports" / "forecast_results.csv"
METRICS_FILE = PROJECT_DIR / "reports" / "model_comparison.csv"

app = FastAPI(
    title="Urban Mobility Demand API",
    description="Read January 2024 zone-hour forecasts and model comparison scores.",
    version="1.0.0",
)


def read_forecasts():
    if not FORECAST_FILE.exists():
        raise HTTPException(
            status_code=503,
            detail="Forecast results are missing. Run the model comparison notebook first.",
        )
    return pd.read_csv(FORECAST_FILE, parse_dates=["pickup_hour"])


@app.get("/health")
def health():
    """Check that the API is running and forecast data is available."""
    return {"status": "ok", "forecast_data_available": FORECAST_FILE.exists()}


@app.get("/zones")
def zones():
    """List pickup zone IDs included in the forecast results."""
    data = read_forecasts()
    return {"pickup_zones": sorted(data["pickup_zone"].astype(int).unique().tolist())}


@app.get("/forecast")
def forecast(pickup_zone: int, forecast_date: date):
    """Return hourly actual and predicted pickups for one zone and date."""
    data = read_forecasts()
    selected = data.loc[
        data["pickup_zone"].eq(pickup_zone)
        & data["pickup_hour"].dt.date.eq(forecast_date)
    ].sort_values("pickup_hour")

    if selected.empty:
        raise HTTPException(
            status_code=404,
            detail="No holdout forecast found for this zone and date. Choose a listed zone and a date from January 25 to 31, 2024.",
        )

    results = []
    for row in selected.to_dict(orient="records"):
        results.append(
            {
                "pickup_hour": row["pickup_hour"].isoformat(),
                "pickup_zone": int(row["pickup_zone"]),
                "actual_pickups": int(row["actual_pickups"]),
                "baseline_prediction": float(row["baseline_prediction"]),
                "lightgbm_prediction": float(row["lightgbm_prediction"]),
                "xgboost_prediction": float(row["xgboost_prediction"]),
            }
        )
    return results


@app.get("/metrics")
def metrics():
    """Return MAE, RMSE, and WAPE for the baseline and both models."""
    if not METRICS_FILE.exists():
        raise HTTPException(
            status_code=503,
            detail="Model scores are missing. Run the model comparison notebook first.",
        )
    return pd.read_csv(METRICS_FILE).to_dict(orient="records")
