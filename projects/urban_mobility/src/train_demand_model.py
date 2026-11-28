"""Train two tree models and compare them with the weekly baseline."""

from pathlib import Path

import pandas as pd
import lightgbm as lgb
import xgboost as xgb


PROJECT_DIR = Path(__file__).resolve().parents[1]
FEATURE_FILE = PROJECT_DIR / "data" / "processed" / "hourly_demand_features.parquet"
BASELINE_FILE = PROJECT_DIR / "reports" / "baseline_metrics.csv"
COMPARISON_FILE = PROJECT_DIR / "reports" / "model_comparison.csv"
FORECAST_FILE = PROJECT_DIR / "reports" / "forecast_results.csv"

FEATURE_COLUMNS = [
    "pickup_zone",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "last_week_pickups",
]


def calculate_scores(actual, predicted):
    absolute_error = (actual - predicted).abs()
    total_actual = actual.sum()
    return {
        "mae_pickups": absolute_error.mean(),
        "rmse_pickups": ((actual - predicted).pow(2).mean()) ** 0.5,
        "wape": absolute_error.sum() / total_actual if total_actual else float("nan"),
    }


def main():
    if not FEATURE_FILE.exists() or not BASELINE_FILE.exists():
        raise FileNotFoundError("Run notebook 03 first to create the features and baseline scores.")

    data = pd.read_parquet(FEATURE_FILE)
    data = data.dropna(subset=["last_week_pickups"]).copy()
    test_start = pd.Timestamp("2024-01-25")
    train = data.loc[data["pickup_hour"].lt(test_start)]
    test = data.loc[data["pickup_hour"].ge(test_start)].copy()

    # Train LightGBM with a small, reproducible set of settings.
    training_data = lgb.Dataset(
        train[FEATURE_COLUMNS], label=train["pickup_count"]
    )
    model = lgb.train(
        {
            "objective": "regression",
            "metric": "rmse",
            "learning_rate": 0.05,
            "num_leaves": 31,
            "seed": 42,
            "num_threads": -1,
            "verbosity": -1,
        },
        training_data,
        num_boost_round=250,
    )

    # Train XGBoost on the same features and training dates for a fair comparison.
    xgb_training_data = xgb.DMatrix(
        train[FEATURE_COLUMNS], label=train["pickup_count"]
    )
    xgb_test_data = xgb.DMatrix(test[FEATURE_COLUMNS])
    xgb_model = xgb.train(
        {
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
            "learning_rate": 0.05,
            "max_depth": 6,
            "seed": 42,
            "nthread": -1,
            "tree_method": "hist",
            "verbosity": 0,
        },
        xgb_training_data,
        num_boost_round=250,
    )

    # Pickup counts cannot be negative, so floor predictions at zero.
    test["model_prediction"] = pd.Series(
        model.predict(test[FEATURE_COLUMNS]), index=test.index
    ).clip(lower=0)
    scores = calculate_scores(test["pickup_count"], test["model_prediction"])

    test["xgboost_prediction"] = pd.Series(
        xgb_model.predict(xgb_test_data), index=test.index
    ).clip(lower=0)
    xgboost_scores = calculate_scores(test["pickup_count"], test["xgboost_prediction"])

    # Keep the holdout predictions so the local API and dashboard can use them.
    forecast_results = test[
        ["pickup_hour", "pickup_zone", "pickup_count", "last_week_pickups",
         "model_prediction", "xgboost_prediction"]
    ].rename(
        columns={
            "pickup_count": "actual_pickups",
            "last_week_pickups": "baseline_prediction",
            "model_prediction": "lightgbm_prediction",
        }
    )

    model_result = {
        "model": "LightGBM regressor",
        "test_start": test_start.date().isoformat(),
        "test_end": test["pickup_hour"].max().date().isoformat(),
        "test_rows": len(test),
        **scores,
    }
    xgboost_result = {
        "model": "XGBoost regressor",
        "test_start": test_start.date().isoformat(),
        "test_end": test["pickup_hour"].max().date().isoformat(),
        "test_rows": len(test),
        **xgboost_scores,
    }
    baseline_result = pd.read_csv(BASELINE_FILE).iloc[0].to_dict()
    comparison = pd.DataFrame([baseline_result, model_result, xgboost_result])
    COMPARISON_FILE.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(COMPARISON_FILE, index=False)
    forecast_results.to_csv(FORECAST_FILE, index=False)

    print(f"Training zone-hour records: {len(train):,}")
    print(f"Test zone-hour records: {len(test):,}")
    print("\nModel comparison (lower scores are better):")
    print(comparison[["model", "mae_pickups", "rmse_pickups", "wape"]].to_string(index=False,
                                                                                   formatters={"wape": "{:.1%}".format}))
    print(f"\nSaved comparison to: {COMPARISON_FILE.relative_to(PROJECT_DIR)}")
    print(f"Saved holdout predictions to: {FORECAST_FILE.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
