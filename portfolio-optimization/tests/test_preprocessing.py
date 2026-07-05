"""Unit tests for src/preprocessing.py"""

import numpy as np

from src.preprocessing import (
    add_returns,
    add_rolling_volatility,
    build_feature_frame,
    clean_price_data,
    detect_outliers,
)


def test_clean_price_data_fills_missing_values(synthetic_price_df):
    cleaned = clean_price_data(synthetic_price_df, method="ffill")
    assert cleaned["Adj Close"].isna().sum() == 0
    assert cleaned["Volume"].isna().sum() == 0


def test_clean_price_data_sorts_index(synthetic_price_df):
    shuffled = synthetic_price_df.sample(frac=1.0, random_state=1)
    cleaned = clean_price_data(shuffled, method="ffill")
    assert cleaned.index.is_monotonic_increasing


def test_add_returns_first_value_is_nan(synthetic_price_df):
    cleaned = clean_price_data(synthetic_price_df)
    with_returns = add_returns(cleaned)
    assert np.isnan(with_returns["daily_return"].iloc[0])
    assert with_returns["daily_return"].iloc[1:].notna().all()


def test_add_rolling_volatility_window_length(synthetic_price_df):
    cleaned = clean_price_data(synthetic_price_df)
    with_returns = add_returns(cleaned)
    result = add_rolling_volatility(with_returns, window=21)
    assert "rolling_vol_21" in result.columns
    # First (window-1) rows should be NaN since there isn't enough history.
    assert result["rolling_vol_21"].iloc[:20].isna().all()
    assert result["rolling_vol_21"].iloc[21:].notna().all()


def test_detect_outliers_flags_extreme_values(synthetic_price_df):
    cleaned = clean_price_data(synthetic_price_df)
    with_returns = add_returns(cleaned)
    # Inject an obvious outlier.
    with_returns.iloc[100, with_returns.columns.get_loc("daily_return")] = 5.0
    flagged = detect_outliers(with_returns, n_std=3.0)
    assert flagged["is_outlier"].iloc[100] == True  # noqa: E712
    assert flagged["is_outlier"].sum() >= 1


def test_build_feature_frame_end_to_end(synthetic_price_df):
    features = build_feature_frame(synthetic_price_df)
    expected_cols = {"daily_return", "log_return", "rolling_mean_21", "rolling_vol_21", "is_outlier"}
    assert expected_cols.issubset(set(features.columns))
    assert features["Adj Close"].isna().sum() == 0
