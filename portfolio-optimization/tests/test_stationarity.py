"""Unit tests for src/stationarity.py"""

import numpy as np
import pandas as pd
import pytest

from src.stationarity import ADFResult, run_adf_test
from src.stationarity import test_price_and_returns as check_price_and_returns
from src.preprocessing import clean_price_data, add_returns


def test_run_adf_test_returns_adfresult(synthetic_returns):
    result = run_adf_test(synthetic_returns, alpha=0.05)
    assert isinstance(result, ADFResult)
    assert 0 <= result.p_value <= 1


def test_stationary_white_noise_is_flagged_stationary():
    rng = np.random.default_rng(0)
    white_noise = pd.Series(rng.normal(0, 1, 500), name="white_noise")
    result = run_adf_test(white_noise, alpha=0.05)
    assert result.is_stationary is True


def test_random_walk_is_flagged_non_stationary():
    rng = np.random.default_rng(0)
    steps = rng.normal(0, 1, 500)
    random_walk = pd.Series(np.cumsum(steps), name="random_walk")
    result = run_adf_test(random_walk, alpha=0.05)
    assert result.is_stationary is False


def test_run_adf_test_raises_on_short_series():
    short_series = pd.Series([1, 2, 3])
    with pytest.raises(ValueError):
        run_adf_test(short_series)


def test_price_and_returns_helper(synthetic_price_df):
    cleaned = clean_price_data(synthetic_price_df)
    with_returns = add_returns(cleaned)
    results = check_price_and_returns(with_returns)
    assert "price" in results
    assert "returns" in results
    # Typical expectation: price level is non-stationary, returns are stationary.
    # (Not asserted strictly here since it's data-dependent, but both must run.)
    assert isinstance(results["price"], ADFResult)
    assert isinstance(results["returns"], ADFResult)
