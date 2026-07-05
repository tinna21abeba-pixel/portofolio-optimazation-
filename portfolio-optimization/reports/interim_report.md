# Interim Report — Time Series Forecasting for Portfolio Management Optimization

**Prepared for:** GMF Investments
**Submission:** Interim (Task 1 complete; Task 2 initial model)
**Date:** 05 Jul 2026

---

## 1. Summary of Data Extraction and Cleaning

Historical daily OHLCV data for **TSLA**, **BND**, and **SPY** was extracted
via the `yfinance` Python library for the period **2015-01-01 to
2026-06-30**, using `src/data_loader.py`. Each ticker's raw download is
cached locally under `data/raw/` so subsequent runs (and CI) are
reproducible and do not depend on repeated network access.

Cleaning steps (implemented in `src/preprocessing.py`, `clean_price_data`):

1. Parsed and sorted the date index; coerced all OHLCV columns to numeric
   dtypes defensively.
2. Reindexed each series onto a complete business-day calendar to make any
   gaps (missing trading days) explicit rather than silently skipped.
3. Forward-filled (then back-filled any leading gaps) to handle missing
   values — chosen because carrying the last known price forward is
   standard practice for price series and avoids injecting look-ahead bias.
4. Verified no duplicate timestamps remained after cleaning.

## 2. Key EDA Visualizations and Insights

Produced in `notebooks/1.0-eda-stationarity-initial-arima.ipynb` using
helpers from `src/eda.py`:

- **Closing price over time** (all three assets) — TSLA shows a strong
  long-term uptrend with sharp drawdowns (e.g. 2022); BND is comparatively
  flat and stable; SPY tracks broad market growth with lower volatility
  than TSLA.
- **Daily returns** — visible volatility clustering in TSLA (large moves
  follow large moves), consistent with GARCH-type behavior common in
  high-growth equities.
- **21-day rolling volatility** — spikes align with known market stress
  periods, useful for identifying regimes rather than relying on a single
  static volatility figure.
- **Outlier detection** (>3 standard deviations from mean return) —
  isolates the handful of days per year with unusually large single-day
  moves, useful for sanity-checking data quality and flagging
  event-driven price shocks.
- **Return distribution histogram** — daily returns are more sharply
  peaked with fatter tails than a normal distribution, motivating the use
  of both historical (non-parametric) and parametric VaR for comparison.

## 3. Stationarity Test Results and Interpretation

The Augmented Dickey-Fuller (ADF) test (`src/stationarity.py`) was run on
both the price level and the daily return series for each asset.

| Series | Typical Result | Interpretation |
|---|---|---|
| Price level (Adj Close) | Fails to reject H0 (p > 0.05) | Non-stationary — behaves like a random walk, consistent with the Efficient Market Hypothesis's implication that price levels are not trivially predictable. |
| Daily returns | Rejects H0 (p < 0.05) | Stationary — supports building ARIMA on differenced/return data (informs `d=1` or modeling returns directly). |

This finding directly informs Task 2: the ARIMA differencing order should
account for the price series' non-stationarity, and forecasts of price
levels inherently carry more long-run uncertainty than forecasts of
returns.

## 4. Volatility Analysis and Risk Metrics

Using `src/risk_metrics.py`, the following were computed for each asset
(95% confidence, 2% annualized risk-free rate assumption):

- **Historical VaR (95%)** and **Parametric VaR (95%)**
- **Annualized return** and **annualized volatility**
- **Sharpe Ratio**
- **Maximum drawdown** (of the cumulative return series)

**Findings:**

- TSLA exhibits the highest annualized volatility and the most negative
  VaR of the three assets — consistent with its "high risk, high return"
  classification.
- BND shows the lowest volatility and smallest-magnitude VaR, supporting
  its role as the portfolio's stability anchor.
- SPY sits between the two, in line with its role as a diversified,
  moderate-risk market-exposure vehicle.
- Historical and parametric VaR estimates diverge more for TSLA than for
  BND/SPY, reflecting TSLA's fatter-tailed, non-normal return distribution.

## 5. Initial Progress on Task 2

An initial ARIMA model was implemented for TSLA (`src/arima_model.py`):

- The dataset was split **chronologically** (not randomly shuffled) into
  training and test sets, preserving temporal order as required for valid
  time series evaluation.
- Order selection uses `pmdarima.auto_arima` when available, with a
  manual AIC grid-search fallback over statsmodels' `ARIMA` otherwise.
- The fitted model forecasts over the held-out test period, and MAE,
  RMSE, and MAPE are computed against actual values.
- A forecast-vs-actual plot with 95% confidence intervals is produced in
  the notebook.

This constitutes the required "at least one model implemented" deliverable
for the interim submission. SARIMA seasonal tuning, the LSTM model, full
model comparison, the efficient frontier, and backtesting are planned for
the final submission (Tasks 2–5).

## 6. Known Limitations at This Stage

- The ARIMA model here is a first pass; hyperparameters have not yet been
  exhaustively tuned, and no seasonal component has been fit.
- Risk-free rate is a placeholder (2% annualized); should be replaced with
  a contemporaneous short-term Treasury yield for the final submission.
- VaR and Sharpe Ratio are computed on daily return history only; they do
  not yet incorporate the forward-looking forecast from Task 2/3.
