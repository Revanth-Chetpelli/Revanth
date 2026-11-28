"""Clean January taxi trips and count pickups by hour and pickup zone."""

from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_FILE = PROJECT_DIR / "data" / "raw" / "yellow_tripdata_2024-01.parquet"
OUTPUT_FILE = PROJECT_DIR / "data" / "processed" / "hourly_zone_demand.parquet"


def main():
    if not RAW_FILE.exists():
        raise FileNotFoundError(f"Source data is missing: {RAW_FILE}")

    # Read only the fields needed for pickup-demand counts and basic checks.
    trips = pd.read_parquet(
        RAW_FILE,
        columns=[
            "tpep_pickup_datetime",
            "tpep_dropoff_datetime",
            "PULocationID",
            "trip_distance",
        ],
    )
    rows_in_file = len(trips)

    # Keep January pickups; the source file also contains a few out-of-month rows.
    january_start = pd.Timestamp("2024-01-01")
    february_start = pd.Timestamp("2024-02-01")
    in_january = trips["tpep_pickup_datetime"].ge(january_start) & trips[
        "tpep_pickup_datetime"
    ].lt(february_start)

    # A usable trip needs a pickup zone, a forward-moving trip, and nonnegative distance.
    valid_trip = (
        trips["PULocationID"].notna()
        & trips["PULocationID"].gt(0)
        & trips["tpep_dropoff_datetime"].ge(trips["tpep_pickup_datetime"])
        & trips["trip_distance"].ge(0)
    )
    clean_trips = trips.loc[in_january & valid_trip].copy()

    # Floor each pickup time to its hour, then count trips in each zone and hour.
    clean_trips["pickup_hour"] = clean_trips["tpep_pickup_datetime"].dt.floor("h")
    hourly_demand = (
        clean_trips.groupby(["pickup_hour", "PULocationID"])
        .size()
        .reset_index(name="pickup_count")
        .rename(columns={"PULocationID": "pickup_zone"})
        .sort_values(["pickup_hour", "pickup_zone"])
        .reset_index(drop=True)
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    hourly_demand.to_parquet(OUTPUT_FILE, index=False)

    print(f"Rows in source file: {rows_in_file:,}")
    print(f"January trips kept after basic checks: {len(clean_trips):,}")
    print(f"Rows removed: {rows_in_file - len(clean_trips):,}")
    print(f"Hourly zone records created: {len(hourly_demand):,}")
    print(f"Pickup zones represented: {hourly_demand['pickup_zone'].nunique():,}")
    print(f"Saved processed data to: {OUTPUT_FILE.relative_to(PROJECT_DIR)}")
    print("\nSample of the result:")
    print(hourly_demand.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
