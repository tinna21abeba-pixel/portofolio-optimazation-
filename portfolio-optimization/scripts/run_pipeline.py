"""
run_pipeline.py
================
Command-line entry point that runs the interim-submission pipeline
end-to-end (data extraction -> cleaning -> stationarity testing -> risk
metrics -> initial ARIMA model) and prints a summary report to stdout.

This exists so the pipeline can be exercised without opening Jupyter,
e.g. in CI, in a cron job, or by a teammate who just wants results fast.

Usage
-----
    python -m scripts.run_pipeline
    python -m scripts.run_pipeline --tickers TSLA BND SPY --start 2015-01-01 --end 2026-06-30
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.arima_model import run_arima_pipeline  # noqa: E402
from src.data_loader import DEFAULT_TICKERS, fetch_all_assets  # noqa: E402
from src.preprocessing import build_feature_frame  # noqa: E402
from src.risk_metrics import risk_summary  # noqa: E402
from src.stationarity import test_price_and_returns  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the GMF interim forecasting pipeline.")
    parser.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS, help="Tickers to process.")
    parser.add_argument("--start", default="2015-01-01", help="Start date (YYYY-MM-DD).")
    parser.add_argument("--end", default="2026-06-30", help="End date (YYYY-MM-DD).")
    parser.add_argument(
        "--arima-ticker", default="TSLA", help="Ticker to run the initial ARIMA model on."
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="Force re-download instead of using cached CSVs."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    logger.info("Fetching data for: %s", args.tickers)
    raw_data = fetch_all_assets(
        args.tickers, start=args.start, end=args.end, use_cache=not args.no_cache
    )

    features = {}
    for ticker, df in raw_data.items():
        features[ticker] = build_feature_frame(df)

    print("\n=== Stationarity (ADF) Results ===")
    for ticker in args.tickers:
        adf = test_price_and_returns(features[ticker])
        print(f"{ticker}: {adf['price'].summary()}")
        print(f"{ticker}: {adf['returns'].summary()}")

    print("\n=== Risk Metrics (95% confidence, rf=2%) ===")
    for ticker in args.tickers:
        summary = risk_summary(features[ticker]["daily_return"], confidence=0.95, risk_free_rate=0.02)
        formatted = ", ".join(f"{k}={v:.4f}" for k, v in summary.items())
        print(f"{ticker}: {formatted}")

    if args.arima_ticker in features:
        print(f"\n=== Initial ARIMA Model ({args.arima_ticker}) ===")
        close_series = features[args.arima_ticker]["Adj Close"].dropna().asfreq("B").ffill()
        result = run_arima_pipeline(close_series, test_size=0.15, seasonal=False)
        print(f"Order: {result.order}")
        print(f"Test metrics: {result.metrics}")


if __name__ == "__main__":
    main()
