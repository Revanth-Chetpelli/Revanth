"""Streamlit dashboard for the saved taxi-demand holdout forecasts."""

from datetime import date

import pandas as pd
import requests
import streamlit as st


API_URL = "http://127.0.0.1:8002"
TEST_START = date(2024, 1, 25)
TEST_END = date(2024, 1, 31)


st.set_page_config(
    page_title="Urban Mobility Demand",
    page_icon=":material/trending_up:",
    layout="wide",
)


@st.cache_data(ttl=300)
def get_zones():
    response = requests.get(f"{API_URL}/zones", timeout=10)
    response.raise_for_status()
    return response.json()["pickup_zones"]


@st.cache_data(ttl=300)
def get_forecast(pickup_zone: int, forecast_date: date):
    response = requests.get(
        f"{API_URL}/forecast",
        params={"pickup_zone": pickup_zone, "forecast_date": forecast_date.isoformat()},
        timeout=10,
    )
    response.raise_for_status()
    return pd.DataFrame(response.json())


@st.cache_data(ttl=300)
def get_model_scores():
    response = requests.get(f"{API_URL}/metrics", timeout=10)
    response.raise_for_status()
    return pd.DataFrame(response.json())


st.title("Urban mobility demand dashboard")
st.caption(
    "Compare observed taxi pickups with the weekly baseline, LightGBM, and XGBoost forecasts."
)

with st.sidebar:
    st.header("Choose a view")
    selected_date = st.date_input(
        "Test date",
        value=TEST_START,
        min_value=TEST_START,
        max_value=TEST_END,
    )

try:
    zone_ids = get_zones()
    with st.sidebar:
        selected_zone = st.selectbox("Pickup zone ID", zone_ids, index=0)

    hourly_data = get_forecast(int(selected_zone), selected_date)
    model_scores = get_model_scores()
except requests.ConnectionError:
    st.error(
        "The forecast API is not running. Start it in a VS Code terminal with "
        "`.venv\\Scripts\\python.exe -m uvicorn src.api:app --reload`, then refresh this page.",
        title="Cannot connect to the API",
    )
    st.stop()
except requests.HTTPError as error:
    st.error(f"The API returned an error: {error}", title="Could not load dashboard data")
    st.stop()

if hourly_data.empty:
    st.info("There are no forecast records for this zone and date.")
    st.stop()

with st.container(horizontal=True):
    st.metric("Observed pickups", f"{hourly_data['actual_pickups'].sum():,.0f}", border=True)
    st.metric("Weekly baseline", f"{hourly_data['baseline_prediction'].sum():,.0f}", border=True)
    st.metric("LightGBM forecast", f"{hourly_data['lightgbm_prediction'].sum():,.0f}", border=True)
    st.metric("XGBoost forecast", f"{hourly_data['xgboost_prediction'].sum():,.0f}", border=True)

chart_data = hourly_data.set_index("pickup_hour")[
    [
        "actual_pickups",
        "baseline_prediction",
        "lightgbm_prediction",
        "xgboost_prediction",
    ]
].rename(
    columns={
        "actual_pickups": "Observed",
        "baseline_prediction": "Same hour last week",
        "lightgbm_prediction": "LightGBM",
        "xgboost_prediction": "XGBoost",
    }
)

with st.container(border=True):
    st.subheader(f"Hourly pickups for zone {selected_zone} on {selected_date}")
    st.line_chart(
        chart_data,
        y_label="Taxi pickups",
        alt=f"Observed hourly taxi pickups and three forecasts for zone {selected_zone}",
    )

with st.container(border=True):
    st.subheader("Forecast scores for the full test week")
    score_table = model_scores[["model", "mae_pickups", "rmse_pickups", "wape"]].rename(
        columns={
            "model": "Model",
            "mae_pickups": "MAE (pickups)",
            "rmse_pickups": "RMSE (pickups)",
            "wape": "WAPE",
        }
    )
    score_table["WAPE"] = score_table["WAPE"].map(lambda value: f"{value:.1%}")
    st.dataframe(score_table, hide_index=True, alt="Forecast error scores for the test week")

st.caption(
    "This dashboard shows the January 25–31, 2024 holdout period. It is for comparing "
    "historical forecasts and does not predict dates beyond the data used in this project."
)
