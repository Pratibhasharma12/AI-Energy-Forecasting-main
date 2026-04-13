# AI-Powered Energy Consumption Forecasting System

An industry-oriented, beginner-friendly machine learning project that forecasts energy consumption using historical time-series patterns, engineered calendar features, and simulated operational signals such as temperature, occupancy, holidays, and renewable generation.

This project is designed for students who want:

- a realistic proof-of-work project for GitHub
- a portfolio-ready machine learning pipeline
- an energy analytics use case without corporate data access
- a practical project aligned with smart infrastructure and sustainability use cases

## Project Explanation

### What is AI-Based Energy Consumption Forecasting?

In simple language:

Energy consumption forecasting means predicting how much electricity or energy will be used in the future. We use historical data like past energy usage, time of day, day of week, weather conditions, occupancy, and holidays. AI or machine learning learns patterns from this data and estimates future demand.

In technical language:

Energy forecasting is a supervised time-series regression problem where a model learns the relationship between historical consumption and explanatory variables such as temporal signals, environmental factors, and operational indicators. The trained model predicts future energy demand over a chosen forecast horizon.

### What problem does it solve?

- prevents overuse and underuse of power resources
- helps schedule power generation and distribution
- reduces electricity procurement cost
- improves energy efficiency planning
- supports maintenance, staffing, and renewable balancing decisions

### Why is it important?

#### Smart cities

- forecast public infrastructure demand
- optimize street lighting and public utility loads
- support sustainable urban planning

#### Electricity boards

- estimate daily or hourly demand
- improve load balancing
- reduce outage risk and peak-time overload

#### Manufacturing plants

- plan machinery operations better
- identify abnormal energy spikes
- reduce waste in production schedules

#### Data centers

- prepare for server and cooling demand
- improve thermal and power efficiency
- manage energy-heavy peak periods

#### Renewable energy companies

- estimate demand against solar or wind supply
- improve storage planning
- reduce grid mismatch during variability

### How companies use forecasting

- shift energy-intensive work away from expensive peak hours
- purchase energy more efficiently in day-ahead markets
- improve HVAC and cooling schedules
- reduce demand charges
- support carbon reduction strategies
- plan expansion using demand evidence instead of guesswork

### Full workflow

1. Data collection: gather historical energy usage and related factors.
2. Preprocessing: sort timestamps, handle missing values, fix duplicates.
3. Feature engineering: create time features and lag-based signals.
4. Model training: train forecasting models on historical patterns.
5. Forecasting: generate future hourly energy estimates.
6. Evaluation: measure prediction quality using RMSE, MAE, R2, and MAPE.
7. Visualization: compare actual vs predicted energy and inspect future trends.

## Tech Stack Options

### Option A: Easiest

- Tools: Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn
- Models: Linear Regression, Decision Tree
- Difficulty: Easy
- GPU required: No
- Expected output: basic forecasting with simple explainability

### Option B: Intermediate

- Tools: Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Joblib
- Models: Linear Regression, Random Forest Regressor
- Difficulty: Medium and beginner-friendly
- GPU required: No
- Expected output: better accuracy, feature-based forecasting, strong GitHub proof

### Option C: Advanced

- Tools: Python, TensorFlow or PyTorch, Pandas, NumPy, Plotly
- Models: LSTM, GRU, hybrid deep learning pipelines
- Difficulty: Advanced
- GPU required: Recommended for faster training
- Expected output: deep learning time-series forecasting with more complexity

### Selected Approach

This project uses **Option B** because it is the best balance for a student who wants quick execution, better model quality than a basic baseline, clean code, and a strong portfolio story without GPU dependency.

## Architecture

```text
Historical / Simulated Energy Data
            |
            v
      Data Cleaning
            |
            v
    Feature Engineering
  (calendar + lag features)
            |
            v
      Model Training
 (Linear Regression, Random Forest)
            |
            v
   Evaluation and Comparison
            |
            v
  Future Energy Forecast Output
            |
            v
  Visualizations + Saved Artifacts
```

### Data Flow

Raw data -> cleaned data -> feature table -> train/test split -> model training -> evaluation -> best model selection -> future forecast -> charts and saved outputs

## Folder Structure

```text
AI-Energy-Forecasting/
│
├── data/
├── notebooks/
├── src/
├── models/
├── outputs/
├── images/
├── docs/
├── README.md
├── requirements.txt
├── .gitignore
└── main.py
```

### Folder Purpose

- `data/`: raw and cleaned datasets
- `notebooks/`: optional EDA notebooks
- `src/`: modular source code
- `models/`: saved trained model
- `outputs/`: metrics, predictions, forecast tables, run summary
- `images/`: charts and README visuals
- `docs/`: architecture and GitHub proof notes

## Installation

### Recommended Python Version

- Python `3.11+`

### Windows

```powershell
cd AI-Energy-Forecasting
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

### Mac/Linux

```bash
cd AI-Energy-Forecasting
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

## How to Run

```bash
python main.py
```

### Pipeline Steps

1. Generate a simulated hourly dataset if none exists.
2. Clean and align data to hourly timestamps.
3. Engineer lag, rolling, and calendar features.
4. Train Linear Regression and Random Forest models.
5. Evaluate models and save the best one.
6. Forecast the next 72 hours.
7. Save CSV outputs and chart images.

## Outputs Generated

### CSV outputs

- `outputs/model_metrics.csv`
- `outputs/best_model_test_predictions.csv`
- `outputs/future_energy_forecast.csv`
- `outputs/run_summary.txt`

### Visual outputs

- `images/energy_usage_overview.png`
- `images/model_comparison.png`
- `images/actual_vs_predicted.png`
- `images/future_forecast.png`

## Virtual Simulation Explanation

This project uses a realistic simulated dataset to mimic how industries monitor power usage.

### Simulated variables

- `temperature_c`
- `humidity_pct`
- `occupancy_index`
- `is_holiday`
- `renewable_generation_kwh`
- `energy_consumption_kwh`

### Why simulation still works as proof-of-work

- companies often begin with pilots and synthetic data before production access
- the ML pipeline is still realistic
- the business logic is still relevant
- it demonstrates problem framing, feature engineering, modeling, evaluation, and communication

### Business simulation steps

1. Treat the data as hourly power usage from a commercial facility.
2. Use the model to predict upcoming demand.
3. Identify future high-consumption periods.
4. Assume the business shifts non-critical operations away from forecasted peaks.
5. Use the graph and forecast CSV as proof of operational insight.

## Evaluation Metrics

- **RMSE**: average prediction error in energy units
- **MAE**: average absolute error
- **R2**: how well the model explains variance
- **MAPE**: average percentage error

## GitHub Upload Strategy

### Best repository names

- `ai-energy-forecasting-system`
- `energy-consumption-forecasting-ml`
- `smart-energy-demand-prediction`

### Good repository description

`Machine learning project for forecasting hourly energy consumption using simulated industrial time-series data, feature engineering, model comparison, and business-ready visualizations.`

### Suggested topics

- `machine-learning`
- `time-series`
- `forecasting`
- `python`
- `energy-analytics`
- `data-science`
- `scikit-learn`
- `sustainability`

### Git commands

```bash
git init
git add .
git commit -m "Initial project scaffold for AI-powered energy forecasting"
git branch -M main
git remote add origin https://github.com/<your-username>/ai-energy-forecasting-system.git
git push -u origin main
```

## README Screenshot / Output Checklist

- dataset preview
- cleaned data preview
- console pipeline run
- model metrics preview
- actual vs predicted chart
- future forecast chart
- repository homepage screenshot

### Suggested file names

- `images/dataset_preview.png`
- `images/cleaned_data_preview.png`
- `images/training_console.png`
- `images/model_comparison.png`
- `images/actual_vs_predicted.png`
- `images/future_forecast.png`
- `images/github_repo_preview.png`

## Learning Outcomes

By completing this project you demonstrate:

- time-series problem understanding
- realistic data simulation
- preprocessing and feature engineering
- classical machine learning for forecasting
- evaluation and model comparison
- visualization and business storytelling
- GitHub project packaging

## Resume Pitch

> Built an AI-powered energy consumption forecasting system using Python, Pandas, Scikit-learn, and time-series feature engineering to predict hourly power demand, compare regression models, and generate business-ready forecasting dashboards using simulated industrial energy data.
