"""
risk_metrics.py
===============
Foundational risk metrics used in Task 1 (EDA) and Task 5 (backtesting):
  - Value at Risk (historical and parametric)
  - Sharpe Ratio (annualized, risk-adjusted return)
  - Max drawdown (used later for backtest evaluation)

All functions accept a pandas Series of periodic (daily) returns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


def historical_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """
    Historical (non-parametric) Value at Risk.

    Returns the loss threshold such that `confidence`% of historical daily
    returns were better than this value. Reported as a negative number
    representing a loss (e.g. -0.032 means a 3.2% one-day loss at the
    given confidence level).
    """
    clean = returns.dropna()
    if clean.empty:
        raise ValueError("Cannot compute VaR on an empty return series.")
    percentile = (1 - confidence) * 100
    return float(np.percentile(clean, percentile))


def parametric_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """
    Parametric (variance-covariance) Value at Risk assuming returns are
    normally distributed. Useful as a sanity check against historical VaR.
    """
    from scipy.stats import norm

    clean = returns.dropna()
    mu, sigma = clean.mean(), clean.std()
    z = norm.ppf(1 - confidence)
    return float(mu + z * sigma)


def sharpe_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """
    Annualized Sharpe Ratio: (mean excess return / std of excess return),
    scaled by sqrt(periods_per_year).

    Parameters
    ----------
    returns : pd.Series
        Periodic (e.g. daily) simple returns.
    risk_free_rate : float
        Annualized risk-free rate (e.g. 0.02 for 2%). Converted to a
        per-period rate internally.
    periods_per_year : int
        Number of return periods per year (252 for daily trading data).
    """
    clean = returns.dropna()
    if clean.empty or np.isclose(clean.std(), 0.0, atol=1e-12):
        return 0.0

    period_rf = (1 + risk_free_rate) ** (1 / periods_per_year) - 1
    excess_returns = clean - period_rf
    ratio = excess_returns.mean() / excess_returns.std()
    return float(ratio * np.sqrt(periods_per_year))


def annualized_return(returns: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Compound annual growth rate implied by a periodic return series."""
    clean = returns.dropna()
    if clean.empty:
        return 0.0
    cumulative = (1 + clean).prod()
    n_periods = len(clean)
    return float(cumulative ** (periods_per_year / n_periods) - 1)


def annualized_volatility(returns: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Annualized standard deviation of returns."""
    clean = returns.dropna()
    return float(clean.std() * np.sqrt(periods_per_year))


def max_drawdown(cumulative_returns: pd.Series) -> float:
    """
    Maximum drawdown of a cumulative return / equity curve series.

    Parameters
    ----------
    cumulative_returns : pd.Series
        A series of cumulative growth factors (e.g. starting at 1.0) or
        an equity curve (e.g. starting at initial capital).

    Returns
    -------
    float
        The maximum peak-to-trough decline, expressed as a negative
        fraction (e.g. -0.25 for a 25% drawdown).
    """
    running_max = cumulative_returns.cummax()
    drawdown = (cumulative_returns - running_max) / running_max
    return float(drawdown.min())


def risk_summary(
    returns: pd.Series,
    confidence: float = 0.95,
    risk_free_rate: float = 0.0,
) -> dict:
    """
    Bundle the key risk metrics for a return series into a single dict,
    convenient for building a summary table in the EDA notebook.
    """
    cumulative = (1 + returns.dropna()).cumprod()
    return {
        "historical_VaR_95": historical_var(returns, confidence),
        "parametric_VaR_95": parametric_var(returns, confidence),
        "annualized_return": annualized_return(returns),
        "annualized_volatility": annualized_volatility(returns),
        "sharpe_ratio": sharpe_ratio(returns, risk_free_rate),
        "max_drawdown": max_drawdown(cumulative) if not cumulative.empty else np.nan,
    }
