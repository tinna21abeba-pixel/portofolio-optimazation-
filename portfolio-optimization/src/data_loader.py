"""
data_loader.py
==============
Responsible for fetching historical OHLCV data for TSLA, BND, and SPY
from YFinance and caching it locally so repeated runs (and CI) do not
depend on network access or hit API rate limits.

Usage
-----
    from src.data_loader import fetch_asset_data, fetch_all_assets

    tsla = fetch_asset_data("TSLA", "2015-01-01", "2026-06-30")
    all_data = fetch_all_assets(["TSLA", "BND", "SPY"], "2015-01-01", "2026-06-30")
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Iterable

import pandas as pd

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# Default tickers used throughout the project (see project brief).
DEFAULT_TICKERS = ["TSLA", "BND", "SPY"]

# Directory used to cache raw downloads so notebooks/tests are reproducible
# and do not need to re-hit the network every run.
RAW_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def _cache_path(ticker: str, start: str, end: str) -> Path:
    """Build a deterministic cache file path for a given ticker/date range."""
    filename = f"{ticker}_{start}_{end}.csv"
    return RAW_DATA_DIR / filename


def fetch_asset_data(
    ticker: str,
    start: str = "2015-01-01",
    end: str = "2026-06-30",
    use_cache: bool = True,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Fetch historical daily OHLCV data for a single ticker via YFinance.

    Parameters
    ----------
    ticker : str
        Ticker symbol, e.g. "TSLA".
    start, end : str
        Date range in "YYYY-MM-DD" format.
    use_cache : bool
        If True, read from / write to a local CSV cache under data/raw/.
    force_refresh : bool
        If True, ignore any existing cache and re-download.

    Returns
    -------
    pd.DataFrame
        Indexed by Date, with columns: Open, High, Low, Close, Adj Close,
        Volume, and a "Ticker" identifier column.
    """
    cache_file = _cache_path(ticker, start, end)

    if use_cache and cache_file.exists() and not force_refresh:
        logger.info("Loading cached data for %s from %s", ticker, cache_file)
        df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
        return df

    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - environment guard
        raise ImportError(
            "yfinance is required to download data. Install it with "
            "`pip install yfinance` or supply a pre-populated cache file "
            f"at {cache_file}."
        ) from exc

    logger.info("Downloading %s from YFinance (%s to %s)", ticker, start, end)
    raw = yf.download(ticker, start=start, end=end, auto_adjust=False, progress=False)

    if raw.empty:
        raise ValueError(
            f"YFinance returned no data for {ticker} between {start} and {end}."
        )

    # yfinance can return a MultiIndex on columns when downloading a single
    # ticker in newer versions; flatten defensively.
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    raw["Ticker"] = ticker
    raw.index.name = "Date"

    if use_cache:
        RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
        raw.to_csv(cache_file)
        logger.info("Cached %s data to %s", ticker, cache_file)

    return raw


def fetch_all_assets(
    tickers: Iterable[str] = DEFAULT_TICKERS,
    start: str = "2015-01-01",
    end: str = "2026-06-30",
    use_cache: bool = True,
    force_refresh: bool = False,
) -> Dict[str, pd.DataFrame]:
    """
    Fetch historical data for multiple tickers.

    Returns
    -------
    Dict[str, pd.DataFrame]
        Mapping of ticker -> DataFrame, e.g. {"TSLA": df, "BND": df, "SPY": df}.
    """
    return {
        ticker: fetch_asset_data(
            ticker, start=start, end=end, use_cache=use_cache, force_refresh=force_refresh
        )
        for ticker in tickers
    }


def combine_close_prices(data: Dict[str, pd.DataFrame], price_col: str = "Adj Close") -> pd.DataFrame:
    """
    Combine a single price column (default: Adj Close) from several assets
    into one wide DataFrame, aligned on Date, for easy correlation/covariance
    analysis and portfolio optimization.

    Parameters
    ----------
    data : dict
        Output of `fetch_all_assets`.
    price_col : str
        Which column to extract from each asset's DataFrame.

    Returns
    -------
    pd.DataFrame
        Columns are ticker symbols, index is Date.
    """
    series = {}
    for ticker, df in data.items():
        if price_col not in df.columns:
            raise KeyError(f"'{price_col}' not found in data for {ticker}.")
        series[ticker] = df[price_col]
    combined = pd.DataFrame(series)
    combined = combined.sort_index()
    return combined


if __name__ == "__main__":  # pragma: no cover - manual/CLI usage
    data = fetch_all_assets()
    for tkr, frame in data.items():
        print(f"{tkr}: {frame.shape[0]} rows, {frame.index.min()} -> {frame.index.max()}")
