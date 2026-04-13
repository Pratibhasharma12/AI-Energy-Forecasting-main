from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
IMAGES_DIR = BASE_DIR / "images"

RAW_DATA_FILE = DATA_DIR / "simulated_energy_consumption.csv"
CLEANED_DATA_FILE = DATA_DIR / "cleaned_energy_consumption.csv"
BEST_MODEL_FILE = MODELS_DIR / "best_energy_forecasting_model.joblib"
METRICS_FILE = OUTPUTS_DIR / "model_metrics.csv"
PREDICTIONS_FILE = OUTPUTS_DIR / "best_model_test_predictions.csv"
FORECAST_FILE = OUTPUTS_DIR / "future_energy_forecast.csv"
RUN_SUMMARY_FILE = OUTPUTS_DIR / "run_summary.txt"

ENERGY_OVERVIEW_PLOT = IMAGES_DIR / "energy_usage_overview.png"
MODEL_COMPARISON_PLOT = IMAGES_DIR / "model_comparison.png"
ACTUAL_VS_PREDICTED_PLOT = IMAGES_DIR / "actual_vs_predicted.png"
FUTURE_FORECAST_PLOT = IMAGES_DIR / "future_forecast.png"

TIMESTAMP_COLUMN = "timestamp"
TARGET_COLUMN = "energy_consumption_kwh"
TEST_HOURS = 24 * 14
FORECAST_HOURS = 72
RANDOM_STATE = 42
HOLIDAY_MM_DD = {"01-01", "01-26", "08-15", "10-02", "12-25"}
