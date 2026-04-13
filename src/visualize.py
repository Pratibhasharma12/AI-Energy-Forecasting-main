import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import (
    ACTUAL_VS_PREDICTED_PLOT,
    ENERGY_OVERVIEW_PLOT,
    FUTURE_FORECAST_PLOT,
    MODEL_COMPARISON_PLOT,
    TIMESTAMP_COLUMN,
)


sns.set_theme(style="whitegrid")


def plot_energy_overview(cleaned_df: pd.DataFrame) -> None:
    ENERGY_OVERVIEW_PLOT.parent.mkdir(parents=True, exist_ok=True)
    recent_data = cleaned_df.tail(24 * 30)

    plt.figure(figsize=(14, 5))
    plt.plot(recent_data[TIMESTAMP_COLUMN], recent_data["energy_consumption_kwh"], color="#0b5ed7", linewidth=1.5)
    plt.title("Energy Consumption Overview (Last 30 Days)")
    plt.xlabel("Timestamp")
    plt.ylabel("Energy Consumption (kWh)")
    plt.tight_layout()
    plt.savefig(ENERGY_OVERVIEW_PLOT, dpi=200)
    plt.close()


def plot_model_comparison(metrics_df: pd.DataFrame) -> None:
    plt.figure(figsize=(8, 5))
    sns.barplot(data=metrics_df, x="model", y="RMSE", hue="model", palette="Blues_d", legend=False)
    plt.title("Model Comparison by RMSE")
    plt.xlabel("Model")
    plt.ylabel("RMSE")
    plt.tight_layout()
    plt.savefig(MODEL_COMPARISON_PLOT, dpi=200)
    plt.close()


def plot_actual_vs_predicted(best_predictions: pd.DataFrame) -> None:
    plt.figure(figsize=(14, 5))
    plt.plot(
        best_predictions[TIMESTAMP_COLUMN],
        best_predictions["actual_energy_kwh"],
        label="Actual",
        color="#1f2937",
        linewidth=1.8,
    )
    plt.plot(
        best_predictions[TIMESTAMP_COLUMN],
        best_predictions["predicted_energy_kwh"],
        label="Predicted",
        color="#dc2626",
        linewidth=1.5,
        alpha=0.85,
    )
    plt.title("Actual vs Predicted Energy Consumption")
    plt.xlabel("Timestamp")
    plt.ylabel("Energy Consumption (kWh)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(ACTUAL_VS_PREDICTED_PLOT, dpi=200)
    plt.close()


def plot_future_forecast(forecast_df: pd.DataFrame) -> None:
    plt.figure(figsize=(14, 5))
    plt.plot(
        forecast_df[TIMESTAMP_COLUMN],
        forecast_df["forecasted_energy_kwh"],
        marker="o",
        linestyle="-",
        color="#15803d",
        linewidth=1.5,
        markersize=3,
    )
    plt.title("Next 72 Hours Energy Forecast")
    plt.xlabel("Timestamp")
    plt.ylabel("Forecasted Energy Consumption (kWh)")
    plt.tight_layout()
    plt.savefig(FUTURE_FORECAST_PLOT, dpi=200)
    plt.close()
