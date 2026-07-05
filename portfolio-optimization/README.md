# Time Series Forecasting for Portfolio Management Optimization

A GMF Investments project applying time series forecasting (ARIMA/SARIMA
and, in the final submission, LSTM) and Modern Portfolio Theory to
historical data for **TSLA**, **BND**, and **SPY**, in order to inform
data-driven portfolio allocation recommendations.

> **Status:** Interim Submission — Task 1 (data extraction, cleaning, EDA,
> stationarity testing, risk metrics) is complete, and Task 2 has an
> initial ARIMA model implemented. Tasks 2 (LSTM + full comparison), 3
> (future forecasting), 4 (portfolio optimization), and 5 (backtesting)
> are planned for the final submission.

---

## 1. Project Overview

As a Financial Analyst at GMF Investments, the goal of this project is to:

1. Extract and clean historical price data for three assets spanning
   different risk/return profiles (TSLA: high-growth; BND: bonds/stability;
   SPY: diversified market exposure).
2. Explore the data statistically (trend, volatility, stationarity, risk).
3. Build and compare forecasting models (ARIMA/SARIMA and LSTM).
4. Use the best model's forecast as one input (alongside historical data
   for the other assets) into a Modern Portfolio Theory optimization to
   recommend portfolio weights.
5. Backtest the resulting strategy against a simple passive benchmark.

Because the Efficient Market Hypothesis implies that predicting exact
future prices from historical prices alone is exceptionally difficult,
these models are treated here as **one input among several** into a
broader decision-making framework — not as a standalone trading signal.

## 2. Repository Structure

```
portfolio-optimization/
├── .vscode/
│   └── settings.json              # Editor/formatter/test-runner config
├── .github/
│   └── workflows/
│       └── unittests.yml          # CI: runs pytest + lint on push/PR
├── .gitignore
├── requirements.txt
├── README.md                       # <- you are here
├── data/
│   ├── raw/                        # Cached, untouched YFinance downloads (gitignored)
│   └── processed/                  # Cleaned/feature-engineered datasets
├── notebooks/
│   ├── __init__.py
│   ├── README.md                   # Notebook index & conventions
│   └── 1.0-eda-stationarity-initial-arima.ipynb
├── src/
│   ├── __init__.py
│   ├── data_loader.py               # Fetch + cache YFinance data
│   ├── preprocessing.py             # Cleaning, returns, rolling volatility, outliers
│   ├── eda.py                       # Reusable plotting helpers
│   ├── stationarity.py              # Augmented Dickey-Fuller testing
│   ├── risk_metrics.py              # VaR, Sharpe Ratio, drawdown
│   └── arima_model.py               # Chronological split, ARIMA fit/forecast/evaluate
├── tests/
│   ├── __init__.py
│   ├── conftest.py                  # Shared synthetic-data fixtures
│   ├── test_data_loader.py
│   ├── test_preprocessing.py
│   ├── test_stationarity.py
│   ├── test_risk_metrics.py
│   └── test_arima_model.py
├── scripts/
│   ├── __init__.py
│   └── run_pipeline.py              # CLI: run the whole interim pipeline end-to-end
└── reports/
    └── interim_report.md            # Interim submission written report
```

**Design principle:** notebooks are for demonstration and narrative only.
All reusable logic lives in `src/` as small, pure, unit-tested functions,
so the same code path is exercised by the notebook, the CLI script
(`scripts/run_pipeline.py`), and the CI test suite — avoiding the common
"one giant untested notebook" anti-pattern.

## 3. Installation

Requires Python 3.10+.

```bash
git clone <this-repo-url>
cd portfolio-optimization

python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

pip install -r requirements.txt
```

## 4. How to Run

### 4.1 Run the notebook

```bash
jupyter notebook notebooks/1.0-eda-stationarity-initial-arima.ipynb
```

Run cells top-to-bottom. The first code cell adds the project root to
`sys.path` so `from src...` imports resolve correctly regardless of
whether Jupyter is launched from the repo root or from `notebooks/`.

### 4.2 Run the full pipeline from the command line

```bash
python -m scripts.run_pipeline
```

Optional arguments:

```bash
python -m scripts.run_pipeline \
    --tickers TSLA BND SPY \
    --start 2015-01-01 \
    --end 2026-06-30 \
    --arima-ticker TSLA
```

This prints ADF stationarity results, risk metrics, and the initial ARIMA
model's test-set performance to stdout.

### 4.3 Run the test suite

```bash
pytest tests/ -v --cov=src --cov-report=term-missing
```

Tests use seeded synthetic price/return data (see `tests/conftest.py`) so
the suite runs fully offline and deterministically — it does not depend
on YFinance/network access, which also makes it safe to run in CI.

## 5. Methodology

| Step | Module | Approach |
|---|---|---|
| Data extraction | `src/data_loader.py` | `yfinance.download`, cached to `data/raw/*.csv` keyed by ticker + date range. |
| Cleaning | `src/preprocessing.py` | Reindex to full business-day calendar, coerce dtypes, forward/back-fill gaps. |
| Feature engineering | `src/preprocessing.py` | Daily simple & log returns, rolling mean/volatility (21-day window), 3-sigma outlier flagging. |
| Stationarity testing | `src/stationarity.py` | Augmented Dickey-Fuller test (`statsmodels.tsa.stattools.adfuller`) on price levels and returns. |
| Risk metrics | `src/risk_metrics.py` | Historical & parametric Value at Risk (95%), annualized Sharpe Ratio, annualized return/volatility, max drawdown. |
| Forecasting (initial) | `src/arima_model.py` | Chronological train/test split; `pmdarima.auto_arima` order selection (statsmodels grid-search fallback); forecast + MAE/RMSE/MAPE evaluation. |

Forecasting (LSTM), portfolio optimization (Modern Portfolio Theory /
Efficient Frontier via PyPortfolioOpt), and strategy backtesting are
scoped for the final submission per the project brief.

## 6. Interim Submission Deliverables Checklist

- [x] Historical data extraction (TSLA, BND, SPY) via YFinance
- [x] Data cleaning and preprocessing, with documented handling of missing values
- [x] Exploratory Data Analysis (trend, returns, rolling volatility, outliers, distribution)
- [x] Stationarity testing (ADF) on price levels and returns, with interpretation
- [x] Risk metrics: Value at Risk (historical + parametric) and Sharpe Ratio
- [x] At least one forecasting model implemented (ARIMA), with chronological train/test split
- [x] Interim report (`reports/interim_report.md`)

See `reports/interim_report.md` for the full written report.

## 7. Team

Kerod · Mahbubah · Feven

## 8. Support

- Slack: `#all-week9`
- Office hours: Mon–Fri, 08:00–15:00 UTC
