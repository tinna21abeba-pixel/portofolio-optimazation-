"""
conftest.py
===========
Shared pytest fixtures. We use synthetic (deterministic, seeded) price
data rather than hitting the real YFinance API in tests, so that CI is
fast, offline, and reproducible.
"""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_price_df() -> pd.DataFrame:
    """
    Generate a synthetic OHLCV-like DataFrame that mimics the shape of
    real YFinance output, with a geometric random walk for the close price
    and a couple of intentionally injected missing values.
    """
    rng = np.random.default_rng(seed=42)
    n = 500
    dates = pd.bdate_range("2023-01-02", periods=n)

    daily_returns = rng.normal(loc=0.0005, scale=0.02, size=n)
    close = 100 * np.cumprod(1 + daily_returns)

    df = pd.DataFrame(
        {
            "Open": close * (1 - 0.002),
            "High": close * (1 + 0.01),
            "Low": close * (1 - 0.01),
            "Close": close,
            "Adj Close": close,
            "Volume": rng.integers(1_000_000, 5_000_000, size=n),
            "Ticker": "TEST",
        },
        index=dates,
    )
    df.index.name = "Date"

    # Inject a few missing values to exercise the cleaning logic.
    df.iloc[10, df.columns.get_loc("Adj Close")] = np.nan
    df.iloc[11, df.columns.get_loc("Adj Close")] = np.nan
    df.iloc[250, df.columns.get_loc("Volume")] = np.nan

    return df


@pytest.fixture
def synthetic_returns() -> pd.Series:
    """A simple synthetic daily return series for risk-metric tests."""
    rng = np.random.default_rng(seed=7)
    n = 252
    dates = pd.bdate_range("2024-01-02", periods=n)
    returns = pd.Series(rng.normal(loc=0.0006, scale=0.015, size=n), index=dates, name="daily_return")
    return returns
