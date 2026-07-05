"""
preprocessing.py
================
Cleaning and feature-engineering utilities shared across the EDA notebook
and the modeling pipeline.

Functions here are intentionally pure (input DataFrame -> output DataFrame)
so they are easy to unit test and reuse.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

NUMERIC_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]


def clean_price_data(df: pd.DataFrame, method: str = "ffill") -> pd.DataFrame:
    """
    Clean a raw OHLCV DataFrame:
      1. Ensure the index is a proper DatetimeIndex sorted ascending.
      2. Coerce numeric columns to numeric dtype (in case of stray strings).
      3. Reindex to a complete business-day calendar so gaps are explicit.
      4. Fill missing values using the requested method.

    Parameters
    ----------
    df : pd.DataFrame
        Raw data as returned by `data_loader.fetch_asset_data`.
    method : str
        One of {"ffill", "bfill", "interpolate", "drop"}.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with no missing values in the numeric columns.
    """
    out = df.copy()

    if not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.index)
    out = out.sort_index()

    present_numeric = [c for c in NUMERIC_COLUMNS if c in out.columns]
    for col in present_numeric:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    # Reindex onto a complete business-day range to expose holes explicitly
    # (e.g. missing trading days that aren't market holidays).
    full_range = pd.date_range(out.index.min(), out.index.max(), freq="B")
    out = out.reindex(full_range)
    out.index.name = "Date"

    n_missing_before = out[present_numeric].isna().sum().sum()

    if method == "ffill":
        out[present_numeric] = out[present_numeric].ffill().bfill()
    elif method == "bfill":
        out[present_numeric] = out[present_numeric].bfill().ffill()
    elif method == "interpolate":
        out[present_numeric] = out[present_numeric].interpolate(method="linear").ffill().bfill()
    elif method == "drop":
        out = out.dropna(subset=present_numeric)
    else:
        raise ValueError(f"Unknown fill method: {method}")

    if "Ticker" in out.columns:
        out["Ticker"] = out["Ticker"].ffill().bfill()

    n_missing_after = out[present_numeric].isna().sum().sum()
    logger.info(
        "clean_price_data: filled %d missing values (method=%s); %d remain",
        n_missing_before - n_missing_after,
        method,
        n_missing_after,
    )

    return out


def add_returns(df: pd.DataFrame, price_col: str = "Adj Close") -> pd.DataFrame:
    """
    Add daily simple and log returns computed from `price_col`.

    Adds columns:
        daily_return      - simple percentage return
        log_return        - logarithmic return
    """
    out = df.copy()
    out["daily_return"] = out[price_col].pct_change()
    out["log_return"] = np.log(out[price_col] / out[price_col].shift(1))
    return out


def add_rolling_volatility(
    df: pd.DataFrame, return_col: str = "daily_return", window: int = 21
) -> pd.DataFrame:
    """
    Add a rolling mean and rolling standard deviation (volatility) of
    returns, using a window in trading days (21 ~ 1 trading month).

    Adds columns:
        rolling_mean_{window}
        rolling_vol_{window}
    """
    out = df.copy()
    out[f"rolling_mean_{window}"] = out[return_col].rolling(window=window).mean()
    out[f"rolling_vol_{window}"] = out[return_col].rolling(window=window).std()
    return out


def detect_outliers(
    df: pd.DataFrame, return_col: str = "daily_return", n_std: float = 3.0
) -> pd.DataFrame:
    """
    Flag days where the return deviates from the mean by more than
    `n_std` standard deviations.

    Adds column:
        is_outlier (bool)
    """
    out = df.copy()
    mean = out[return_col].mean()
    std = out[return_col].std()
    lower, upper = mean - n_std * std, mean + n_std * std
    out["is_outlier"] = (out[return_col] < lower) | (out[return_col] > upper)
    return out


def build_feature_frame(
    df: pd.DataFrame,
    price_col: str = "Adj Close",
    vol_window: int = 21,
    outlier_std: float = 3.0,
    fill_method: str = "ffill",
) -> pd.DataFrame:
    """
    Convenience pipeline that runs clean -> returns -> rolling volatility ->
    outlier detection in one call. This is the function the notebook and
    the modeling scripts should call for a ready-to-analyze DataFrame.
    """
    out = clean_price_data(df, method=fill_method)
    out = add_returns(out, price_col=price_col)
    out = add_rolling_volatility(out, window=vol_window)
    out = detect_outliers(out, n_std=outlier_std)
    return out
