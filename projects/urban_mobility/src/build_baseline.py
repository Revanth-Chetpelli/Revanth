"""Create a complete hourly demand table and evaluate a simple weekly baseline."""

from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEMAND_FILE = PROJECT_DIR / "data" / "processed" / "hourly_zone_demand.parquet"
FEATURE_FILE = PROJECT_DIR / "data" / "processed" / "hourly_demand_features.parquet"
METRICS_FILE = PROJECT_DIR / "reports" / "baseline_metrics.csv"


def main():
    if not DEMAND_FILE.exists():
        raise FileNotFoundError(f"Run the demand preparation step first: {DEMAND_FILE}")

    demand = pd.read_parquet(DEMAND_FILE)
    zones = sorted(demand["pickup_zone"].unique())
    hours = pd.date_range("2024-01-01", "2024-02-01", freq="h", inclusive="left")

    # Add rows for hours with no recorded pickups so each zone has a complete time series.
    full_index = pd.MultiIndex.from_product(
        [hours, zones], names=["pickup_hour", "pickup_zone"]
    )
    complete_demand = (
        demand.set_index(["pickup_hour", "pickup_zone"])
        .reindex(full_index, fill_value=0)
        .reset_index()
        .sort_values(["pickup_zone", "pickup_hour"])
        .reset_index(drop=True)
    )

    # These calendar fields are known in advance and help describe recurring patterns.
    complete_demand["hour_of_day"] = complete_demand["pickup_hour"].dt.hour
    complete_demand["day_of_week"] = complete_demand["pickup_hour"].dt.dayofweek
    complete_demand["is_weekend"] = complete_demand["day_of_week"].isin([5, 6]).astype(int)

    # Baseline: predict each hour using the same zone and hour one week earlier.
    complete_demand["last_week_pickups"] = complete_demand.groupby("pickup_zone")[
        "pickup_count"
    ].shift(168)

    # Hold out the final seven days. Earlier rows are used only as historical context.
    test_start = pd.Timestamp("2024-01-25")
    evaluation = complete_demand.loc[
        complete_demand["pickup_hour"].ge(test_start)
        & complete_demand["last_week_pickups"].notna()
    ].copy()
    evaluation["absolute_error"] = (
        evaluation["pickup_count"] - evaluation["last_week_pickups"]
    ).abs()

    mae = evaluation["absolute_error"].mean()
    rmse = (evaluation["absolute_error"].pow(2).mean()) ** 0.5
    total_actual = evaluation["pickup_count"].sum()
    wape = evaluation["absolute_error"].sum() / total_actual if total_actual else float("nan")

    metrics = pd.DataFrame(
        [{
            "model": "same hour last week",
            "test_start": test_start.date().isoformat(),
            "test_end": evaluation["pickup_hour"].max().date().isoformat(),
            "test_rows": len(evaluation),
            "mae_pickups": mae,
            "rmse_pickups": rmse,
            "wape": wape,
        }]
    )

    FEATURE_FILE.parent.mkdir(parents=True, exist_ok=True)
    METRICS_FILE.parent.mkdir(parents=True, exist_ok=True)
    complete_demand.to_parquet(FEATURE_FILE, index=False)
    metrics.to_csv(METRICS_FILE, index=False)

    print(f"Complete zone-hour rows: {len(complete_demand):,}")
    print(f"Hours per zone: {complete_demand.groupby('pickup_zone').size().min()} to "
          f"{complete_demand.groupby('pickup_zone').size().max()}")
    print(f"Evaluation rows (last 7 days): {len(evaluation):,}")
    print(f"Mean absolute error: {mae:.2f} pickups")
    print(f"Root mean squared error: {rmse:.2f} pickups")
    print(f"Weighted absolute percentage error: {wape:.1%}")
    print(f"Saved forecasting table: {FEATURE_FILE.relative_to(PROJECT_DIR)}")
    print(f"Saved baseline metrics: {METRICS_FILE.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
