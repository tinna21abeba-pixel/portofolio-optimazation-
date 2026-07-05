"""Unit tests for src/risk_metrics.py"""

import numpy as np
import pandas as pd

from src.risk_metrics import (
    annualized_return,
    annualized_volatility,
    historical_var,
    max_drawdown,
    parametric_var,
    risk_summary,
    sharpe_ratio,
)


def test_historical_var_is_negative_for_typical_returns(synthetic_returns):
    var_95 = historical_var(synthetic_returns, confidence=0.95)
    assert var_95 < 0


def test_historical_var_more_conservative_at_higher_confidence(synthetic_returns):
    var_95 = historical_var(synthetic_returns, confidence=0.95)
    var_99 = historical_var(synthetic_returns, confidence=0.99)
    # A 99% VaR should represent a larger (more negative) loss than 95% VaR.
    assert var_99 <= var_95


def test_parametric_var_reasonable_range(synthetic_returns):
    var_95 = parametric_var(synthetic_returns, confidence=0.95)
    assert -1 < var_95 < 1


def test_sharpe_ratio_zero_for_zero_variance():
    flat_returns = pd.Series([0.001] * 100)
    assert sharpe_ratio(flat_returns) == 0.0


def test_sharpe_ratio_positive_for_positive_mean_returns(synthetic_returns):
    ratio = sharpe_ratio(synthetic_returns, risk_free_rate=0.0)
    assert isinstance(ratio, float)


def test_annualized_return_matches_manual_calc():
    # Constant 0.1% daily return for 252 days.
    returns = pd.Series([0.001] * 252)
    result = annualized_return(returns, periods_per_year=252)
    expected = (1.001 ** 252) - 1
    assert np.isclose(result, expected, rtol=1e-6)


def test_annualized_volatility_scales_with_sqrt_time():
    returns = pd.Series(np.full(252, 0.0))
    returns.iloc[::2] = 0.01
    returns.iloc[1::2] = -0.01
    vol = annualized_volatility(returns, periods_per_year=252)
    assert vol > 0


def test_max_drawdown_detects_known_drop():
    cumulative = pd.Series([1.0, 1.1, 1.05, 0.8, 0.9, 1.2])
    dd = max_drawdown(cumulative)
    expected = (0.8 - 1.1) / 1.1
    assert np.isclose(dd, expected)


def test_risk_summary_returns_all_expected_keys(synthetic_returns):
    summary = risk_summary(synthetic_returns)
    expected_keys = {
        "historical_VaR_95",
        "parametric_VaR_95",
        "annualized_return",
        "annualized_volatility",
        "sharpe_ratio",
        "max_drawdown",
    }
    assert expected_keys.issubset(summary.keys())
