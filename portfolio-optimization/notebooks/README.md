# Notebooks

| Notebook | Purpose | Tasks Covered |
|---|---|---|
| `1.0-eda-stationarity-initial-arima.ipynb` | Data extraction, cleaning, EDA, ADF stationarity testing, risk metrics, and an initial ARIMA model for TSLA. | Task 1 (full) + Task 2 (initial model) |

## Conventions

- Notebooks are for **demonstration, narrative, and visualization only**.
  All reusable logic (data fetching, cleaning, feature engineering,
  statistical tests, risk metrics, and modeling) lives in `src/` as
  importable, unit-tested functions. This keeps the notebook readable and
  ensures the same logic can be reused in `scripts/run_pipeline.py` and is
  covered by `tests/`.
- Each notebook adds the project root to `sys.path` at the top so `from
  src...` imports work whether the notebook is run from the repository
  root or from within `notebooks/`.
- Run notebooks top-to-bottom; cells are not designed to be run out of order.

## Adding a new notebook

Future notebooks (e.g. `2.0-lstm-model.ipynb`, `3.0-forecast-and-portfolio.ipynb`
for the final submission) should follow the same numbering convention
(`<order>-<short-description>.ipynb`) and import from `src/` rather than
redefining logic inline.
