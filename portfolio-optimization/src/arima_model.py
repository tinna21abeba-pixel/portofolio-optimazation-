"""
arima_model.py
==============
Initial ARIMA/SARIMA forecasting model for Tesla (TSLA) closing prices,
built for Task 2. This module covers the "at least one model implemented"
requirement for the interim submission; SARIMA seasonal tuning and the
LSTM model are left for the final submission.

Design notes
------------
- `chronological_train_test_split` enforces a temporal split (no shuffling),
  as required by the assignment brief.
- `auto_arima` from pmdarima is used when available for order selection;
  a manual statsmodels ARIMA fallback is provided so the module still works
  in environments without pmdarima installed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

logger = logging.getLogger(__name__)


def chronological_train_test_split(
    series: pd.Series, test_size: float = 0.2
) -> Tuple[pd.Series, pd.Series]:
    """
    Split a time series chronologically (no shuffling) into train/test sets.

    Parameters
    ----------
    series : pd.Series
        Time-indexed series (e.g. Adj Close prices), sorted ascending by date.
    test_size : float
        Fraction of observations to hold out for the test set, taken from
        the END of the series (most recent period), consistent with the
        project brief (e.g. train 2015-2024, test 2025-2026).

    Returns
    -------
    (train, test) : Tuple[pd.Series, pd.Series]
    """
    if not series.index.is_monotonic_increasing:
        raise ValueError("Series must be sorted chronologically before splitting.")

    n = len(series)
    split_idx = int(n * (1 - test_size))
    train, test = series.iloc[:split_idx], series.iloc[split_idx:]
    logger.info(
        "Chronological split: train=%d obs (%s -> %s), test=%d obs (%s -> %s)",
        len(train), train.index.min(), train.index.max(),
        len(test), test.index.min(), test.index.max(),
    )
    return train, test


@dataclass
class ARIMAResult:
    """Container for a fitted ARIMA model and its test-set forecast."""

    order: Tuple[int, int, int]
    model: object
    forecast: pd.Series
    conf_int: Optional[pd.DataFrame]
    metrics: dict


def find_best_order(train: pd.Series, seasonal: bool = False, m: int = 5) -> Tuple[int, int, int]:
    """
    Determine the best (p, d, q) order using pmdarima's auto_arima if
    available; falls back to a small manual grid search over statsmodels
    ARIMA otherwise.

    Parameters
    ----------
    train : pd.Series
        Training series (e.g. Adj Close prices).
    seasonal : bool
        Whether to search seasonal (SARIMA) orders too.
    m : int
        Seasonal period (5 for a trading week) if seasonal=True.
    """
    try:
        import pmdarima as pm

        model = pm.auto_arima(
            train,
            seasonal=seasonal,
            m=m if seasonal else 1,
            stepwise=True,
            suppress_warnings=True,
            error_action="ignore",
            trace=False,
        )
        order = model.order
        logger.info(
            "auto_arima selected order=%s (seasonal_order=%s)",
            order, getattr(model, "seasonal_order", None),
        )
        return order
    except ImportError:
        logger.warning("pmdarima not installed; falling back to manual grid search over (p,d,q).")
        return _manual_grid_search(train)


def _manual_grid_search(
    train: pd.Series, max_p: int = 3, max_d: int = 2, max_q: int = 3
) -> Tuple[int, int, int]:
    """Small brute-force AIC grid search fallback when pmdarima is unavailable."""
    from statsmodels.tsa.arima.model import ARIMA

    best_aic = np.inf
    best_order = (1, 1, 1)
    for p in range(max_p + 1):
        for d in range(max_d + 1):
            for q in range(max_q + 1):
                try:
                    fit = ARIMA(train, order=(p, d, q)).fit()
                    if fit.aic < best_aic:
                        best_aic = fit.aic
                        best_order = (p, d, q)
                except Exception:  # noqa: BLE001 - some orders may not converge
                    continue
    logger.info("Manual grid search selected order=%s (AIC=%.2f)", best_order, best_aic)
    return best_order


def fit_arima(train: pd.Series, order: Tuple[int, int, int]):
    """Fit a statsmodels ARIMA model with the given order on the training series."""
    from statsmodels.tsa.arima.model import ARIMA

    model = ARIMA(train, order=order)
    fitted = model.fit()
    logger.info("Fitted ARIMA%s | AIC=%.2f, BIC=%.2f", order, fitted.aic, fitted.bic)
    return fitted


def forecast_and_evaluate(
    fitted_model, test: pd.Series, alpha: float = 0.05
) -> ARIMAResult:
    """
    Generate a forecast over the test horizon and compute MAE, RMSE, MAPE
    against the actual test values.
    """
    steps = len(test)
    forecast_result = fitted_model.get_forecast(steps=steps)
    forecast_mean = forecast_result.predicted_mean
    forecast_mean.index = test.index
    conf_int = forecast_result.conf_int(alpha=alpha)
    conf_int.index = test.index

    mae = mean_absolute_error(test, forecast_mean)
    rmse = np.sqrt(mean_squared_error(test, forecast_mean))
    mape = float(np.mean(np.abs((test - forecast_mean) / test)) * 100)

    metrics = {"MAE": mae, "RMSE": rmse, "MAPE": mape}
    logger.info("ARIMA test-set performance: %s", metrics)

    order = fitted_model.model.order if hasattr(fitted_model.model, "order") else None
    return ARIMAResult(
        order=order,
        model=fitted_model,
        forecast=forecast_mean,
        conf_int=conf_int,
        metrics=metrics,
    )


def run_arima_pipeline(
    series: pd.Series, test_size: float = 0.2, seasonal: bool = False, m: int = 5
) -> ARIMAResult:
    """
    End-to-end convenience function: split -> select order -> fit -> forecast
    -> evaluate. This is the single entry point the notebook calls for the
    interim submission's "at least one model implemented" deliverable.
    """
    train, test = chronological_train_test_split(series, test_size=test_size)
    order = find_best_order(train, seasonal=seasonal, m=m)
    fitted = fit_arima(train, order=order)
    return forecast_and_evaluate(fitted, test)
