import numpy as np
import pandas as pd

from src.config import FORECAST_HOURS, HOLIDAY_MM_DD, TARGET_COLUMN, TEST_HOURS, TIMESTAMP_COLUMN


def clean_energy_data(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned[TIMESTAMP_COLUMN] = pd.to_datetime(cleaned[TIMESTAMP_COLUMN])
    cleaned = cleaned.sort_values(TIMESTAMP_COLUMN).drop_duplicates(subset=TIMESTAMP_COLUMN)
    cleaned = cleaned.set_index(TIMESTAMP_COLUMN).asfreq("h")

    numeric_columns = cleaned.select_dtypes(include=["number"]).columns
    cleaned[numeric_columns] = cleaned[numeric_columns].interpolate(limit_direction="both")
    cleaned["is_holiday"] = cleaned["is_holiday"].round().fillna(0).astype(int)

    return cleaned.reset_index()


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    frame = df.copy()
    timestamps = pd.to_datetime(frame[TIMESTAMP_COLUMN])

    frame["hour"] = timestamps.dt.hour
    frame["day_of_week"] = timestamps.dt.dayofweek
    frame["month"] = timestamps.dt.month
    frame["day_of_year"] = timestamps.dt.dayofyear
    frame["is_weekend"] = (frame["day_of_week"] >= 5).astype(int)
    frame["sin_hour"] = np.sin(2 * np.pi * frame["hour"] / 24)
    frame["cos_hour"] = np.cos(2 * np.pi * frame["hour"] / 24)
    frame["sin_day_of_week"] = np.sin(2 * np.pi * frame["day_of_week"] / 7)
    frame["cos_day_of_week"] = np.cos(2 * np.pi * frame["day_of_week"] / 7)
    frame["sin_month"] = np.sin(2 * np.pi * frame["month"] / 12)
    frame["cos_month"] = np.cos(2 * np.pi * frame["month"] / 12)
    return frame


def create_modeling_frame(df: pd.DataFrame, drop_target_na: bool = True) -> pd.DataFrame:
    frame = add_calendar_features(df)
    shifted_target = frame[TARGET_COLUMN].shift(1)

    frame["lag_1h"] = frame[TARGET_COLUMN].shift(1)
    frame["lag_24h"] = frame[TARGET_COLUMN].shift(24)
    frame["lag_168h"] = frame[TARGET_COLUMN].shift(168)
    frame["rolling_mean_24h"] = shifted_target.rolling(window=24).mean()
    frame["rolling_std_24h"] = shifted_target.rolling(window=24).std()
    frame["rolling_mean_168h"] = shifted_target.rolling(window=168).mean()
    frame["temperature_lag_24h"] = frame["temperature_c"].shift(24)

    feature_columns = get_feature_columns(frame)
    frame = frame.dropna(subset=feature_columns)
    if drop_target_na:
        frame = frame.dropna(subset=[TARGET_COLUMN])

    return frame.reset_index(drop=True)


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    excluded = {TIMESTAMP_COLUMN, TARGET_COLUMN}
    return [column for column in df.columns if column not in excluded]


def split_train_test(modeling_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df = modeling_df.iloc[:-TEST_HOURS].copy()
    test_df = modeling_df.iloc[-TEST_HOURS:].copy()
    return train_df, test_df


def build_future_exogenous(cleaned_df: pd.DataFrame, horizon_hours: int = FORECAST_HOURS) -> pd.DataFrame:
    history = add_calendar_features(cleaned_df)
    last_timestamp = history[TIMESTAMP_COLUMN].max()
    future_timestamps = pd.date_range(last_timestamp + pd.Timedelta(hours=1), periods=horizon_hours, freq="h")
    future = pd.DataFrame({TIMESTAMP_COLUMN: future_timestamps})
    future = add_calendar_features(future)

    def _merge_profile(keys: list[str], column: str) -> pd.Series:
        profile = history.groupby(keys, dropna=False)[column].mean().reset_index()
        merged = future.merge(profile, on=keys, how="left")
        if merged[column].isna().any():
            fallback = history.groupby(["hour"])[column].mean()
            merged[column] = merged[column].fillna(merged["hour"].map(fallback))
        return merged[column]

    future["temperature_c"] = _merge_profile(["month", "hour"], "temperature_c")
    future["humidity_pct"] = _merge_profile(["month", "hour"], "humidity_pct")
    future["occupancy_index"] = _merge_profile(["day_of_week", "hour"], "occupancy_index")
    future["renewable_generation_kwh"] = _merge_profile(["month", "hour"], "renewable_generation_kwh")
    future["is_holiday"] = (
        future[TIMESTAMP_COLUMN].dt.strftime("%m-%d").isin(HOLIDAY_MM_DD).astype(int)
    )

    return future[
        [
            TIMESTAMP_COLUMN,
            "temperature_c",
            "humidity_pct",
            "occupancy_index",
            "is_holiday",
            "renewable_generation_kwh",
        ]
    ]
