from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import BEST_MODEL_FILE, FORECAST_HOURS, RANDOM_STATE, TARGET_COLUMN, TIMESTAMP_COLUMN
from src.features import build_future_exogenous, create_modeling_frame, get_feature_columns


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    denominator = np.clip(np.abs(y_true), a_min=1e-6, a_max=None)
    mape = float(np.mean(np.abs((y_true - y_pred) / denominator)) * 100)
    return {"RMSE": rmse, "MAE": mae, "R2": r2, "MAPE": mape}


def train_models(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_columns: list[str],
) -> dict[str, Any]:
    models = {
        "LinearRegression": LinearRegression(),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=120,
            max_depth=10,
            min_samples_split=4,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
    }

    trained_models: dict[str, Any] = {}
    metrics_rows: list[dict[str, float | str]] = []
    predictions_frames: list[pd.DataFrame] = []

    X_train = train_df[feature_columns]
    y_train = train_df[TARGET_COLUMN]
    X_test = test_df[feature_columns]
    y_test = test_df[TARGET_COLUMN]

    for model_name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        metrics = evaluate_predictions(y_test, predictions)
        metrics_rows.append({"model": model_name, **metrics})
        trained_models[model_name] = model

        model_predictions = pd.DataFrame(
            {
                TIMESTAMP_COLUMN: test_df[TIMESTAMP_COLUMN],
                "actual_energy_kwh": y_test.values,
                "predicted_energy_kwh": predictions,
                "model": model_name,
            }
        )
        predictions_frames.append(model_predictions)

    metrics_df = pd.DataFrame(metrics_rows).sort_values("RMSE").reset_index(drop=True)
    all_predictions = pd.concat(predictions_frames, ignore_index=True)
    best_model_name = metrics_df.iloc[0]["model"]
    best_model = trained_models[best_model_name]
    best_predictions = all_predictions[all_predictions["model"] == best_model_name].copy()

    BEST_MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, BEST_MODEL_FILE)

    return {
        "metrics_df": metrics_df,
        "all_predictions": all_predictions,
        "best_predictions": best_predictions,
        "best_model_name": best_model_name,
        "best_model": best_model,
    }


def recursive_forecast(
    model: Any,
    cleaned_df: pd.DataFrame,
    horizon_hours: int = FORECAST_HOURS,
) -> pd.DataFrame:
    history = cleaned_df.copy()
    future_exogenous = build_future_exogenous(cleaned_df, horizon_hours=horizon_hours)
    forecasts: list[dict[str, float | pd.Timestamp]] = []

    for step in range(horizon_hours):
        next_row = future_exogenous.iloc[[step]].copy()
        candidate = pd.concat(
            [history, next_row.assign(**{TARGET_COLUMN: np.nan})],
            ignore_index=True,
        )
        candidate_features = create_modeling_frame(candidate, drop_target_na=False)
        feature_columns = get_feature_columns(candidate_features)
        next_features = candidate_features.tail(1)[feature_columns]
        prediction = float(model.predict(next_features)[0])

        next_row[TARGET_COLUMN] = prediction
        history = pd.concat([history, next_row], ignore_index=True)
        forecasts.append(
            {
                TIMESTAMP_COLUMN: next_row.iloc[0][TIMESTAMP_COLUMN],
                "forecasted_energy_kwh": round(prediction, 2),
            }
        )

    return pd.DataFrame(forecasts)
