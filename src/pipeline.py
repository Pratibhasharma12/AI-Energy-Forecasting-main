from pathlib import Path

from src.config import (
    CLEANED_DATA_FILE,
    FORECAST_FILE,
    IMAGES_DIR,
    METRICS_FILE,
    MODELS_DIR,
    OUTPUTS_DIR,
    PREDICTIONS_FILE,
    RUN_SUMMARY_FILE,
)
from src.data_loader import load_or_create_dataset
from src.features import clean_energy_data, create_modeling_frame, get_feature_columns, split_train_test
from src.modeling import recursive_forecast, train_models
from src.visualize import (
    plot_actual_vs_predicted,
    plot_energy_overview,
    plot_future_forecast,
    plot_model_comparison,
)


def save_run_summary(best_model_name: str, metrics_df, forecast_df) -> None:
    summary_lines = [
        "AI-Powered Energy Consumption Forecasting System",
        "=" * 55,
        f"Best model: {best_model_name}",
        "",
        "Model metrics:",
        metrics_df.to_string(index=False),
        "",
        "Forecast preview:",
        forecast_df.head(10).to_string(index=False),
    ]

    RUN_SUMMARY_FILE.write_text("\n".join(summary_lines), encoding="utf-8")


def ensure_directories() -> None:
    for directory in [OUTPUTS_DIR, CLEANED_DATA_FILE.parent, MODELS_DIR, IMAGES_DIR, Path("docs")]:
        directory.mkdir(parents=True, exist_ok=True)


def run_pipeline() -> None:
    ensure_directories()

    print("1. Loading or generating dataset...")
    raw_df = load_or_create_dataset()

    print("2. Cleaning data...")
    cleaned_df = clean_energy_data(raw_df)
    cleaned_df.to_csv(CLEANED_DATA_FILE, index=False)

    print("3. Engineering features...")
    modeling_df = create_modeling_frame(cleaned_df)
    feature_columns = get_feature_columns(modeling_df)
    train_df, test_df = split_train_test(modeling_df)

    print("4. Training models...")
    training_result = train_models(train_df, test_df, feature_columns)
    metrics_df = training_result["metrics_df"]
    best_predictions = training_result["best_predictions"]
    best_model = training_result["best_model"]
    best_model_name = training_result["best_model_name"]

    metrics_df.to_csv(METRICS_FILE, index=False)
    best_predictions.to_csv(PREDICTIONS_FILE, index=False)

    print("5. Generating future forecast...")
    forecast_df = recursive_forecast(best_model, cleaned_df)
    forecast_df.to_csv(FORECAST_FILE, index=False)

    print("6. Saving visualizations...")
    plot_energy_overview(cleaned_df)
    plot_model_comparison(metrics_df)
    plot_actual_vs_predicted(best_predictions)
    plot_future_forecast(forecast_df)

    save_run_summary(best_model_name, metrics_df, forecast_df)

    print("\nPipeline completed successfully.")
    print(f"Best model: {best_model_name}")
    print(f"Metrics saved to: {METRICS_FILE}")
    print(f"Forecast saved to: {FORECAST_FILE}")
