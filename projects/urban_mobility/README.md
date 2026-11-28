# Urban mobility demand forecasting

This project uses January 2024 New York City yellow taxi trips to compare a simple weekly baseline with LightGBM and XGBoost hourly pickup forecasts. It is written as a small VS Code project with five notebooks, a local API, and a Streamlit dashboard.

## Results

The test holdout covers January 25-31, 2024 and contains 43,680 zone-hour records.

| Model | MAE (pickups) | RMSE (pickups) | WAPE |
| --- | ---: | ---: | ---: |
| Same hour last week | 3.0386 | 10.3881 | 18.76% |
| LightGBM | 3.2932 | 10.4311 | 20.34% |
| XGBoost | 3.2931 | 10.4053 | 20.33% |

The weekly baseline had the lowest error on this holdout. The dashboard lets you inspect hourly values for one zone and date. For zone 1, it shows 7 observed pickups on January 31, compared with 5 from the baseline and 8 from each model.

## Run in VS Code

1. Put `yellow_tripdata_2024-01.parquet` in `data/raw/`.
2. Create and activate a virtual environment and install the packages:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

3. Run notebooks `01`, `02`, `03`, `04`, and `06` in order. Notebook 06 demonstrates the API. The saved CSV results in `reports/` are used by the API and dashboard.
4. In one VS Code terminal, start the API:

   ```powershell
   uvicorn src.api:app --port 8002
   ```

5. In a second terminal, start the dashboard:

   ```powershell
   streamlit run src/dashboard.py --server.port 8502
   ```

6. Open the dashboard at `http://localhost:8502` and the API documentation at `http://127.0.0.1:8002/docs`.

## Project files

- `notebooks/`: audit, preparation, baseline, model, output analysis, and API use.
- `src/`: data preparation, baseline generation, model training, API, and dashboard.
- `reports/`: test predictions and compact model comparison metrics.
- `urban github/`: saved dashboard screenshots.
- `data/raw/` and `data/processed/`: local data files, excluded from GitHub.

This project folder is the refreshed Urban Mobility version in this repository: [Urban Mobility project files](https://github.com/Revanth-Chetpelli/Revanth/tree/main/projects/urban_mobility).

This is a historical one-week comparison, not a live taxi demand service. January 2024 results should not be treated as current forecasts.
