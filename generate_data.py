#!/usr/bin/env python3
"""
generate_data.py — One-time helper to produce a deterministic sample data.csv.

Run this ONCE to regenerate data.csv:
    python generate_data.py

The file is already committed to the repo — this script is provided
for transparency and reproducibility.
"""

import numpy as np
import pandas as pd

SEED = 42
N_ROWS = 10_000

np.random.seed(SEED)

# Simulate a random walk of close prices starting at 100
returns = np.random.normal(loc=0.0001, scale=0.01, size=N_ROWS)
close = 100 * np.cumprod(1 + returns)

# Realistic OHLCV columns (pipeline only uses `close`)
df = pd.DataFrame(
    {
        "timestamp": pd.date_range("2020-01-01", periods=N_ROWS, freq="1min"),
        "open": close * np.random.uniform(0.999, 1.001, N_ROWS),
        "high": close * np.random.uniform(1.000, 1.005, N_ROWS),
        "low": close * np.random.uniform(0.995, 1.000, N_ROWS),
        "close": close,
        "volume": np.random.randint(100, 10_000, N_ROWS),
    }
)

df.to_csv("data.csv", index=False)
print(f"data.csv written: {N_ROWS} rows")