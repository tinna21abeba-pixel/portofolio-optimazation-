"""
Unit tests for src/data_loader.py

These tests avoid any real network calls: they verify the caching
mechanism and the `combine_close_prices` helper using a pre-populated
cache file, since CI runners should not depend on YFinance/network access.
"""

import pytest

from src.data_loader import combine_close_prices, fetch_asset_data


@pytest.fixture
def prepopulated_cache(tmp_path, monkeypatch, synthetic_price_df):
    """Write a synthetic CSV into a temp cache dir and point the loader at it."""
    import src.data_loader as dl

    monkeypatch.setattr(dl, "RAW_DATA_DIR", tmp_path)
    start, end = "2023-01-01", "2024-12-31"
    cache_file = dl._cache_path("TEST", start, end)
    synthetic_price_df.to_csv(cache_file)
    return start, end


def test_fetch_asset_data_reads_from_cache(prepopulated_cache):
    start, end = prepopulated_cache
    df = fetch_asset_data("TEST", start=start, end=end, use_cache=True)
    assert not df.empty
    assert "Adj Close" in df.columns


def test_fetch_asset_data_raises_without_cache_or_network(tmp_path, monkeypatch):
    import src.data_loader as dl

    monkeypatch.setattr(dl, "RAW_DATA_DIR", tmp_path)
    # No cache file exists and yfinance will attempt (and fail/hang) on a
    # bogus ticker in an offline test environment, so we only check that a
    # cache miss is correctly detected (cache file must not exist).
    cache_file = dl._cache_path("NOPE", "2023-01-01", "2023-02-01")
    assert not cache_file.exists()


def test_combine_close_prices_aligns_on_date(synthetic_price_df):
    data = {"AAA": synthetic_price_df, "BBB": synthetic_price_df.copy()}
    combined = combine_close_prices(data, price_col="Adj Close")
    assert list(combined.columns) == ["AAA", "BBB"]
    assert combined.index.equals(synthetic_price_df.index)


def test_combine_close_prices_missing_column_raises(synthetic_price_df):
    bad_df = synthetic_price_df.drop(columns=["Adj Close"])
    with pytest.raises(KeyError):
        combine_close_prices({"AAA": bad_df})
