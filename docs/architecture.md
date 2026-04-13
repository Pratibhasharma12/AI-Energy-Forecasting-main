# Architecture Notes

## System Overview

The project follows a lightweight batch-forecasting architecture:

1. Historical energy data is loaded or simulated.
2. Data is cleaned and aligned to hourly timestamps.
3. Time-based and lag-based features are created.
4. Multiple models are trained and evaluated.
5. The best model is saved.
6. A recursive forecast produces the next 72 hours of demand.
7. Results are exported as CSV files and visualization images.

## Data Flow

```text
Simulated Dataset
    -> Cleaning
    -> Feature Engineering
    -> Train/Test Split
    -> Model Training
    -> Evaluation
    -> Best Model Selection
    -> Future Forecast
    -> CSV Outputs + PNG Visuals
```

## Why this architecture is industry-aligned

- modular pipeline structure
- reproducible data generation
- model comparison instead of guessing with one model
- saved artifacts for reuse and auditability
- business-friendly output files and charts
