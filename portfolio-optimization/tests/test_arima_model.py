"""
Unit tests for src/arima_model.py

Full ARIMA fitting is slow, so these tests focus on the chronological
split logic (a critical, easy-to-get-wrong requirement of the brief) and
leave full model-fit/evaluation to notebook-level integration checks.
"""

import numpy as np
import pandas as pd
import pytest

from src.arima_model import chronological_train_test_split


def test_split_preserves_order_and_no_shuffling():
    dates = pd.bdate_range("2020-01-01", periods=100)
    series = pd.Series(np.arange(100), index=dates)
    train, test = chronological_train_test_split(series, test_size=0.2)

    assert len(train) == 80
    assert len(test) == 20
    # Test set must be strictly after the train set (chronological, not random).
    assert train.index.max() < test.index.min()
    assert list(train.values) == list(range(80))
    assert list(test.values) == list(range(80, 100))


def test_split_raises_if_not_sorted():
    dates = pd.bdate_range("2020-01-01", periods=10)
    series = pd.Series(np.arange(10), index=dates)
    shuffled = series.sample(frac=1.0, random_state=0)
    with pytest.raises(ValueError):
        chronological_train_test_split(shuffled)


def test_split_respects_test_size_fraction():
    dates = pd.bdate_range("2020-01-01", periods=50)
    series = pd.Series(np.arange(50), index=dates)
    train, test = chronological_train_test_split(series, test_size=0.3)
    assert len(test) == 15
    assert len(train) == 35
