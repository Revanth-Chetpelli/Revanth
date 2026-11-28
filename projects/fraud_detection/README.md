# Fraud detection with transaction history

This project uses the PaySim transaction dataset to identify transactions that may deserve fraud review. It is built in Python with a small set of notebooks, one FastAPI service, and one Streamlit dashboard.

## Project results

The dataset contains 6,362,620 transactions, with 8,213 fraud labels (about 0.13%). The evaluation uses chronological train, validation, and test periods to keep later transactions out of training.

On the held-out test period, tabular XGBoost reached **0.990076 average precision**. XGBoost with four account-history features reached **0.989810**. The difference is very small, and the simpler tabular model is used by the API.

Average precision is used because fraud is rare. It is not the same as accuracy, and these scores are specific to this synthetic dataset and time split.

## Screenshots

Dashboard preview:

![Fraud detection dashboard](screenshots/fraud_dashboard.png)

The interactive API page is shown in [the API guide](docs/api_guide.md).

## Folder guide

```text
fraud_detection/
├── docs/                 # Project explanation and API guide
├── models/               # Locally saved model; not uploaded to GitHub
├── notebooks/            # Four project notebooks, in run order
├── reports/              # Small model summary used by the dashboard
├── screenshots/          # Project screenshots
├── src/                  # Small shared project package
├── tests/                # Test folder
├── app/                  # FastAPI prediction service and Streamlit dashboard
├── data/
│   ├── raw/              # Local PaySim CSV; not uploaded to GitHub
│   └── processed/        # Generated features; not uploaded to GitHub
├── requirements.txt
└── README.md
```

## Recreate the project in VS Code

1. Put the PaySim source file at `data/raw/paysim.csv`.
2. Create and activate a project virtual environment, then install packages:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

3. Open and run notebooks `01` through `04` in order. In notebook 04, run the final evaluation cell and **“10. Save the model and dashboard results.”** This creates the local model and the small dashboard summary file.
4. In a VS Code terminal opened at this project folder, start the API:

   ```powershell
   uvicorn app.api:app --port 8001
   ```

5. In a second terminal, start the dashboard:

   ```powershell
   streamlit run app/dashboard.py --server.port 8503
   ```

6. Open the dashboard at `http://localhost:8503`. The API's interactive page is at `http://127.0.0.1:8001/docs`.

The dashboard compares fraud counts by transaction type and displays test scores for both XGBoost versions. Its transaction form sends the entered values to the API and shows a model score against the selected review threshold.

## Notebook order

1. `01_data_audit.ipynb` — inspect the data, fraud imbalance, and possible leakage.
2. `02_data_preparation.ipynb` — prepare features and create chronological data splits.
3. `03_tabular_model.ipynb` — compare logistic regression, Random Forest, and XGBoost.
4. `04_graph_features.ipynb` — add earlier sender/receiver activity counts and compare XGBoost with and without them.

## Limitations

- PaySim is synthetic data, so this result does not establish real-world fraud performance.
- The data uses simulated steps rather than real transaction timestamps.
- The API returns a review score. It does not make a final fraud decision.
- Raw data, generated features, the virtual environment, and the model binary are excluded from GitHub. Recreate them by following the steps above.

See [the project walkthrough](docs/project_walkthrough.md) and [the API guide](docs/api_guide.md) for a plain-language explanation.

The [existing Fraud Graph GitHub page](https://github.com/Revanth-Chetpelli/Revanth/tree/main/fraud-graph) is the previously published version. This refreshed `fraud_detection` package is included in the companion submission ZIP and has not yet been pushed.
