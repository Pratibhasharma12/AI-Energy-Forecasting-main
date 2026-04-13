from pathlib import Path

import pandas as pd

from src.config import RAW_DATA_FILE, TIMESTAMP_COLUMN
from src.simulate_data import generate_simulated_energy_data


def ensure_parent_directory(file_path: Path) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)


def load_or_create_dataset() -> pd.DataFrame:
    ensure_parent_directory(RAW_DATA_FILE)
    if RAW_DATA_FILE.exists():
        return pd.read_csv(RAW_DATA_FILE, parse_dates=[TIMESTAMP_COLUMN])

    dataset = generate_simulated_energy_data()
    dataset.to_csv(RAW_DATA_FILE, index=False)
    return dataset
