"""
eda.py
======
Reusable plotting helpers for exploratory data analysis (Task 1). Kept
separate from the notebook so plotting logic can be unit-tested for
correctness (e.g. correct columns are used) and reused across notebooks.

All functions return a matplotlib Figure/Axes so the caller (notebook)
decides whether to `plt.show()`, save to file, or embed in a report.
"""

from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd


def plot_closing_price(df: pd.DataFrame, price_col: str = "Adj Close", title: Optional[str] = None, ax=None):
    """Line plot of closing price over time."""
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df.index, df[price_col], linewidth=1.2)
    ax.set_title(title or f"{price_col} Over Time")
    ax.set_xlabel("Date")
    ax.set_ylabel(price_col)
    ax.grid(alpha=0.3)
    return ax


def plot_daily_returns(
    df: pd.DataFrame, return_col: str = "daily_return", title: Optional[str] = None, ax=None
):
    """Line plot of daily percentage returns to visualize volatility clustering."""
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 4))
    ax.plot(df.index, df[return_col], linewidth=0.6, color="darkorange")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(title or "Daily Returns")
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily Return")
    ax.grid(alpha=0.3)
    return ax


def plot_rolling_volatility(
    df: pd.DataFrame, vol_col: str = "rolling_vol_21", title: Optional[str] = None, ax=None
):
    """Line plot of rolling standard deviation (volatility) of returns."""
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 4))
    ax.plot(df.index, df[vol_col], color="crimson", linewidth=1.0)
    ax.set_title(title or "Rolling Volatility")
    ax.set_xlabel("Date")
    ax.set_ylabel("Rolling Std Dev of Returns")
    ax.grid(alpha=0.3)
    return ax


def plot_return_distribution(df: pd.DataFrame, return_col: str = "daily_return", bins: int = 100, ax=None):
    """Histogram of daily returns, useful for spotting fat tails / skew."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))
    ax.hist(df[return_col].dropna(), bins=bins, color="steelblue", edgecolor="white")
    ax.set_title("Distribution of Daily Returns")
    ax.set_xlabel("Daily Return")
    ax.set_ylabel("Frequency")
    ax.grid(alpha=0.3)
    return ax


def plot_outliers(
    df: pd.DataFrame, return_col: str = "daily_return", outlier_col: str = "is_outlier", ax=None
):
    """Scatter of returns with outliers highlighted."""
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 4))
    ax.plot(df.index, df[return_col], linewidth=0.5, color="grey", label="Daily Return")
    outliers = df[df[outlier_col]]
    ax.scatter(outliers.index, outliers[return_col], color="red", s=15, label="Outlier", zorder=5)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Daily Returns with Outliers Flagged")
    ax.legend()
    ax.grid(alpha=0.3)
    return ax
