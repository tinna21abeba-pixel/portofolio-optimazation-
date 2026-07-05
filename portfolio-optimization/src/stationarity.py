"""
stationarity.py
===============
Utilities for testing stationarity of a time series using the Augmented
Dickey-Fuller (ADF) test, which is a prerequisite check before fitting
ARIMA-family models (informs the 'd' differencing order).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd
from statsmodels.tsa.stattools import adfuller

logger = logging.getLogger(__name__)


@dataclass
class ADFResult:
    """Structured result of an Augmented Dickey-Fuller test."""

    series_name: str
    adf_statistic: float
    p_value: float
    n_lags: int
    n_obs: int
    critical_values: dict
    is_stationary: bool
    alpha: float = 0.05

    def summary(self) -> str:
        verdict = "STATIONARY" if self.is_stationary else "NON-STATIONARY"
        return (
            f"ADF test for '{self.series_name}': "
            f"statistic={self.adf_statistic:.4f}, p-value={self.p_value:.4f}, "
            f"lags used={self.n_lags}, n_obs={self.n_obs} -> {verdict} "
            f"(alpha={self.alpha})"
        )


def run_adf_test(series: pd.Series, alpha: float = 0.05, autolag: str = "AIC") -> ADFResult:
    """
    Run the Augmented Dickey-Fuller test on a single series.

    Null hypothesis (H0): the series has a unit root (i.e. is non-stationary).
    We reject H0 (declare stationarity) when p-value < alpha.

    Parameters
    ----------
    series : pd.Series
        The time series to test (e.g. closing prices or daily returns).
    alpha : float
        Significance level for the stationarity decision.
    autolag : str
        Lag selection criterion passed to statsmodels' adfuller.

    Returns
    -------
    ADFResult
    """
    clean_series = series.dropna()
    if len(clean_series) < 10:
        raise ValueError("Series too short to run a meaningful ADF test.")

    stat, p_value, n_lags, n_obs, crit_values, _ = adfuller(clean_series, autolag=autolag)

    result = ADFResult(
        series_name=series.name or "series",
        adf_statistic=stat,
        p_value=p_value,
        n_lags=n_lags,
        n_obs=n_obs,
        critical_values=crit_values,
        is_stationary=bool(p_value < alpha),
        alpha=alpha,
    )
    logger.info(result.summary())
    return result


def test_price_and_returns(
    df: pd.DataFrame, price_col: str = "Adj Close", return_col: str = "daily_return", alpha: float = 0.05
) -> dict:
    """
    Convenience helper that runs the ADF test on both the raw price level
    series and the return series, since the standard finding is that price
    levels are non-stationary (a random walk) while returns are stationary.

    Returns
    -------
    dict
        {"price": ADFResult, "returns": ADFResult}
    """
    results = {}
    if price_col in df.columns:
        results["price"] = run_adf_test(df[price_col].rename(price_col), alpha=alpha)
    if return_col in df.columns:
        results["returns"] = run_adf_test(df[return_col].rename(return_col), alpha=alpha)
    return results
