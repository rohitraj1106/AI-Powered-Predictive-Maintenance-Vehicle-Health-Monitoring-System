"""
Generate synthetic sensor data for demo/testing.
Creates ~500 rows with realistic ranges, ~20% anomalous readings, and
timestamps spanning 30 days at ~1-hour intervals.
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# Realistic sensor ranges (normal operating)
NORMAL_RANGES = {
    "engine_temp": (80, 100),
    "oil_pressure": (30, 55),
    "coolant_temp": (80, 100),
    "engine_rpm": (700, 3500),
    "vibration": (0.5, 2.5),
    "fuel_consumption": (6.0, 12.0),
    "battery_voltage": (12.6, 14.4),
    "tire_pressure": (30, 35),
    "speed": (0, 120),
    "engine_load": (15, 70),
}

# Anomalous ranges (values that indicate problems)
ANOMALOUS_RANGES = {
    "engine_temp": (115, 135),       # overheating
    "oil_pressure": (10, 20),        # low oil pressure
    "coolant_temp": (110, 130),      # overheating
    "engine_rpm": (5000, 6500),      # over-revving
    "vibration": (4.0, 6.0),         # excessive vibration
    "fuel_consumption": (18.0, 28.0),# high fuel use
    "battery_voltage": (10.5, 11.8), # dying battery
    "tire_pressure": (22, 27),       # low tire pressure
    "speed": (140, 180),             # excessive speed
    "engine_load": (85, 98),         # overloaded
}


def generate_sample_data(n_rows: int = 500, anomaly_ratio: float = 0.20,
                         seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic vehicle sensor data.

    Args:
        n_rows: Number of data rows to generate.
        anomaly_ratio: Fraction of rows with anomalous readings.
        seed: Random seed for reproducibility.

    Returns:
        DataFrame with timestamp + 10 sensor columns.
    """
    np.random.seed(seed)

    # Generate timestamps: 30 days, ~hourly intervals with some jitter
    start_time = datetime(2025, 6, 1, 8, 0, 0)
    timestamps = []
    current = start_time
    for _ in range(n_rows):
        timestamps.append(current)
        # Add ~1 hour with ±15 min jitter
        current += timedelta(minutes=np.random.randint(45, 80))

    data = {"timestamp": timestamps}
    n_anomalous = int(n_rows * anomaly_ratio)
    anomalous_indices = set(np.random.choice(n_rows, n_anomalous, replace=False))

    # Generate normal + anomalous data for each sensor
    for sensor, (normal_low, normal_high) in NORMAL_RANGES.items():
        values = np.zeros(n_rows)
        anom_low, anom_high = ANOMALOUS_RANGES[sensor]

        for i in range(n_rows):
            if i in anomalous_indices:
                # ~60% chance of this specific sensor being anomalous in an anomalous row
                if np.random.random() < 0.6:
                    values[i] = np.random.uniform(anom_low, anom_high)
                else:
                    values[i] = np.random.uniform(normal_low, normal_high)
            else:
                values[i] = np.random.uniform(normal_low, normal_high)

        # Add some realistic noise / trends
        noise = np.random.normal(0, (normal_high - normal_low) * 0.02, n_rows)
        values += noise

        # Round appropriately
        if sensor in ("engine_rpm", "speed"):
            values = np.round(values, 0)
        elif sensor in ("battery_voltage",):
            values = np.round(values, 2)
        else:
            values = np.round(values, 1)

        data[sensor] = values

    # Introduce correlated anomalies:
    # High engine_temp often comes with high coolant_temp
    for i in anomalous_indices:
        if data["engine_temp"][i] > 110:
            data["coolant_temp"][i] = data["engine_temp"][i] + np.random.uniform(-5, 10)

    # Sprinkle in a few missing values (~2% of cells)
    df = pd.DataFrame(data)
    n_missing = int(n_rows * len(NORMAL_RANGES) * 0.02)
    for _ in range(n_missing):
        row = np.random.randint(0, n_rows)
        col = np.random.choice(list(NORMAL_RANGES.keys()))
        df.at[row, col] = np.nan

    return df


if __name__ == "__main__":
    df = generate_sample_data()
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "sample_sensor_data.csv")
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df)} rows -> {output_path}")
    print(f"Columns: {list(df.columns)}")
    print(f"Missing values: {df.isnull().sum().sum()}")
    print(df.head())
