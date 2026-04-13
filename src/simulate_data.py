import numpy as np
import pandas as pd

from src.config import HOLIDAY_MM_DD, RANDOM_STATE, TARGET_COLUMN, TIMESTAMP_COLUMN


def generate_simulated_energy_data(
    start: str = "2023-01-01 00:00:00",
    end: str = "2024-12-31 23:00:00",
) -> pd.DataFrame:
    """Create a realistic hourly energy dataset for portfolio use."""
    rng = np.random.default_rng(RANDOM_STATE)
    timestamps = pd.date_range(start=start, end=end, freq="h")
    df = pd.DataFrame({TIMESTAMP_COLUMN: timestamps})

    df["hour"] = df[TIMESTAMP_COLUMN].dt.hour
    df["day_of_week"] = df[TIMESTAMP_COLUMN].dt.dayofweek
    df["month"] = df[TIMESTAMP_COLUMN].dt.month
    df["day_of_year"] = df[TIMESTAMP_COLUMN].dt.dayofyear
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_holiday"] = (
        df[TIMESTAMP_COLUMN].dt.strftime("%m-%d").isin(HOLIDAY_MM_DD).astype(int)
    )

    annual_temperature = 11 * np.sin(2 * np.pi * df["day_of_year"] / 365.25 - 0.8)
    daily_temperature = 4 * np.sin(2 * np.pi * (df["hour"] - 6) / 24)
    df["temperature_c"] = 24 + annual_temperature + daily_temperature + rng.normal(0, 1.5, len(df))

    humidity_noise = rng.normal(0, 4, len(df))
    df["humidity_pct"] = np.clip(
        62 - 0.45 * (df["temperature_c"] - 24) + humidity_noise,
        25,
        95,
    )

    office_hours = ((df["hour"] >= 8) & (df["hour"] <= 19)).astype(int)
    df["occupancy_index"] = (
        18
        + 42 * office_hours * (1 - df["is_weekend"])
        + 10 * ((df["hour"] >= 18) & (df["hour"] <= 22)).astype(int)
        - 8 * df["is_holiday"]
        + rng.normal(0, 3, len(df))
    )
    df["occupancy_index"] = np.clip(df["occupancy_index"], 5, 80)

    solar_curve = np.sin(np.pi * (df["hour"] - 6) / 12)
    solar_curve = np.where(solar_curve > 0, solar_curve, 0)
    summer_factor = 0.8 + 0.4 * np.sin(2 * np.pi * (df["day_of_year"] - 80) / 365.25)
    df["renewable_generation_kwh"] = np.clip(
        45 * solar_curve * summer_factor + rng.normal(0, 2.5, len(df)),
        0,
        None,
    )

    cooling_load = np.clip(df["temperature_c"] - 24, 0, None) * 6.0
    heating_load = np.clip(18 - df["temperature_c"], 0, None) * 4.0
    weekend_penalty = -22 * df["is_weekend"]
    holiday_penalty = -28 * df["is_holiday"]
    evening_peak = 24 * (((df["hour"] >= 18) & (df["hour"] <= 22)).astype(int))
    industrial_base = 290 + 18 * (df["day_of_week"] <= 4).astype(int)
    random_noise = rng.normal(0, 7, len(df))

    df[TARGET_COLUMN] = (
        industrial_base
        + 2.7 * df["occupancy_index"]
        + cooling_load
        + heating_load
        + evening_peak
        + weekend_penalty
        + holiday_penalty
        - 0.35 * df["renewable_generation_kwh"]
        + random_noise
    )
    df[TARGET_COLUMN] = np.clip(df[TARGET_COLUMN], 120, None).round(2)

    missing_idx = rng.choice(df.index, size=max(10, len(df) // 200), replace=False)
    df.loc[missing_idx, "temperature_c"] = np.nan
    missing_idx = rng.choice(df.index, size=max(10, len(df) // 220), replace=False)
    df.loc[missing_idx, "humidity_pct"] = np.nan

    return df[
        [
            TIMESTAMP_COLUMN,
            "temperature_c",
            "humidity_pct",
            "occupancy_index",
            "is_holiday",
            "renewable_generation_kwh",
            TARGET_COLUMN,
        ]
    ]
