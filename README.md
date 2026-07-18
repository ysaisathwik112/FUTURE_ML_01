# 📈 Enterprise Sales & Demand Forecasting Platform

An end-to-end machine learning application for forecasting sales and product
demand from historical business data — built to demonstrate production-style
ML engineering, not just a notebook.

## Overview

Upload historical sales data, validate and clean it, engineer time-series
features, train and compare multiple regression models, forecast demand over
custom horizons, and generate plain-language business insights — all inside
a single Streamlit dashboard.

**Status:** v1.4 — the working end-to-end pipeline, hardened with
dtype-safe validation/cleaning and friendly error handling, styled in a
premium black-and-gold theme, all currency displayed in Indian Rupees
(₹ Lakh/Crore), and stress-tested with a full automated page-by-page
walkthrough. See [Changelog](#changelog) and
[Future Improvements](#future-improvements) for what's deferred.

## Features

- **Data validation** — missing values, duplicates, dtypes, invalid dates,
  and IQR-based outlier detection, before anything is trained.
- **Data cleaning** — duplicate removal, date parsing, missing-value
  imputation, chronological sorting (per group).
- **Feature engineering** — calendar features, group-aware lag features,
  rolling mean/median/std/min/max, cumulative sales, growth rate, and
  business-context features (price change, days since promotion, inventory
  ratio) — every feature comes with a plain-language explanation.
- **Model training & comparison** — chronological train/test split (no
  look-ahead bias), MAE/MSE/RMSE/MAPE/R²/Adjusted R²/CV score, automatic
  best-model selection.
- **Forecasting** — recursive multi-step forecasting for 7/30/90/182/365-day
  or custom horizons, sliceable by store, region, product, or category.
- **Business insights** — auto-generated executive summary: top performers,
  declining segments, seasonality, promotion lift, inventory notes, and
  recommendations.
- **Visualizations** — Matplotlib/Seaborn only (no Plotly/Altair/Bokeh):
  trend, forecast, actual-vs-predicted, residuals, feature importance,
  model comparison, monthly/quarterly/yearly sales, rolling average, demand
  distribution, category breakdown, correlation heatmap.
- **Exports** — cleaned dataset (CSV), evaluation metrics (CSV), trained
  model (.pkl), forecast (CSV), and a PDF evaluation/insights report.

## Architecture

```
app.py                      Streamlit UI — page router + session state
src/
  config.py                 Paths, constants, horizon presets, model seed
  logger.py                 Shared logging setup
  data_validation.py        Dataset profiling (ValidationReport)
  data_cleaning.py          Cleaning pipeline (CleaningResult)
  feature_engineering.py    Calendar/lag/rolling/business features
  modeling.py                Multi-model training & evaluation
  forecasting.py            Recursive multi-step forecasting
  insights.py                Business insight generation
  visualization.py           Matplotlib/Seaborn chart library
  exports.py                 CSV/Excel/PDF/model export helpers
scripts/
  generate_sample_data.py   Synthetic demo dataset generator
data/
  sample_sales_data.csv     Bundled synthetic dataset
```

The pipeline is intentionally modular: each stage (`validate → clean →
engineer → train → forecast → summarize`) is a pure function/dataclass in
`src/`, and `app.py` only wires them to Streamlit widgets and session state.

## Installation

```bash
git clone <this-repo>
cd sales_forecast_app
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Requires Python 3.13.11 (see `runtime.txt`).

## Deployment

### Streamlit Community Cloud
1. Push this repo to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io), create a new app
   pointing at `app.py`.
3. `requirements.txt` and `runtime.txt` are picked up automatically.

### Hugging Face Spaces
1. Create a new Space with SDK = **Streamlit**.
2. Push this repo's contents to the Space's git remote.
3. Ensure `app.py` is at the repo root (it is) — HF Spaces auto-detects it.

## Folder Structure

See [Architecture](#architecture) above.

## Model Details

| Model | Type | Notes |
|---|---|---|
| Linear Regression | Linear | Fast baseline |
| Ridge Regression | Linear (L2) | Regularized baseline |
| Random Forest | Ensemble (bagging) | Captures non-linearities |
| XGBoost | Ensemble (boosting) | Typically strongest on tabular time-series features |
| HistGradientBoosting | Ensemble (boosting) | Fast, handles missing values natively |

All models are trained on a **chronological** (non-shuffled) train/test
split, since a random split would leak future information into training —
a common mistake in time-series ML.

## Evaluation Metrics

MAE, MSE, RMSE, MAPE, R², Adjusted R², time-series cross-validation RMSE,
training time, and inference time are computed for every model and ranked
in the Model Comparison page. Residual plots, actual-vs-predicted scatter,
and feature importance are also generated for the best model.

## Changelog

### v1.4 — Golden theme
**Visual only** — verified with the full pytest suite (38 tests) and the
complete `AppTest` page-by-page walkthrough after the change; both pass.
- Re-themed from neon green to a rich black-and-gold palette: warm
  near-black backgrounds (`#0B0904` → `#1E190F`) with metallic gold
  (`#FFD700`), champagne gold (`#FFE347`), and bronze-gold (`#B8860B`,
  `#8C6D1F`) accents. Alert red stays a distinct warm red (`#E85D4B`) so
  errors remain visually distinct from "good/best" gold highlights.
  All CSS variable *names* were kept identical to the neon theme (only
  their color values changed), so every structural rule — including the
  v1.3.1 text-visibility fixes for buttons, dropdowns, chips, and
  labels — carried over correctly without needing to be re-derived.
- Chart palette re-themed to match: primary/forecast lines in metallic
  and champagne gold, bar charts use a `YlOrBr` (pale-gold-to-bronze)
  colormap sampled to avoid the too-dark bronze end blending into the
  background, and the "best model" highlight now uses the brightest
  gold in the palette.
- Streamlit's native theme config (`.streamlit/config.toml`) updated to
  match, so widgets that read the theme directly (like the dataframe
  grid) stay consistent with the custom CSS.

### v1.3.1 — Text visibility fix
**Root cause found**: the global rule that colors all page text
(`h1, h2, h3, h4, p, span, label, div { color: var(--text-primary) }`)
directly targets the `<p>`/`<span>` elements Streamlit renders *inside*
buttons — which is more specific than letting that text simply inherit
color from its parent `<button>`. As a result, primary/download buttons
were rendering their label text in low-contrast off-white instead of the
intended dark text on the bright neon gradient, and secondary buttons
were similarly off-color. Fixed by giving every button's inner
`p`/`span`/`div` an explicit `!important` color matching its button
style (dark text on primary/download buttons, neon green on secondary).
- Also hardened, defensively, several other spots that render text
  outside the normal component tree or via BaseWeb internals: the
  select/multiselect dropdown **options popover** (explicit dark
  background + light text + neon hover, since it renders in a portal
  that can otherwise fall back to a light default), multiselect chip
  text, the file-uploader's "Browse files" button, slider tick/value
  labels, checkbox/radio/toggle/input labels outside the sidebar, and
  links (which default to browser blue — replaced with neon green to
  match the no-blue palette and stay visible against the dark
  background).
- Verified with the full pytest suite (38 tests), the complete `AppTest`
  page-by-page walkthrough, and a live boot check — all pass with no
  functional changes; this was a pure CSS specificity fix.

### v1.3 — Futuristic neon theme + Indian Rupee (₹) formatting
**Visual only** — no ML model, calculation, data pipeline, or workflow
logic was touched. Verified by re-running the full pytest suite (38
tests) and a complete `AppTest` walkthrough of every page/button after
every change; all pass.

- Full dark neon redesign: matte-black/graphite background
  (`#090909`/`#121212`/`#1B1B1B`), neon green/lime/emerald/amber/yellow
  accents (`#00FF84`, `#39FF14`, `#00E676`, `#FFB000`, `#FFD60A`),
  neon red reserved for alerts/errors only — no blue, violet, or purple
  anywhere in the theme.
- Glassmorphic cards with glowing neon borders and hover lift on metric
  cards, expanders, and the file-upload dropzone.
- Gradient neon page titles, a glass-panel hero banner on Home, glowing
  gradient buttons with hover/active states, neon-underlined tabs, a
  glowing progress bar, and a neon scrollbar accent.
- Subtle-only animations per the brief: a fade-in on page load, hover
  glow transitions on cards/buttons, and focus glow on inputs — no
  distracting motion.
- **Currency conversion**: every monetary value in the app now displays
  in Indian Rupees with proper Lakh/Crore formatting instead of USD.
  Added `src/currency.py` (`format_inr_full` for Indian-grouped exact
  amounts like ₹12,45,000, `format_inr_compact` for headline KPIs like
  ₹54.80 Lakh / ₹8.40 Cr). Applied to: Business Insights headline
  metrics, Forecast Dashboard summary metrics, and the y/x-axis tick
  labels on every chart that plots the sales/revenue/forecast magnitude
  (sales trend, forecast, monthly/quarterly/yearly sales, rolling
  average, demand distribution, sales-by-category, forecast confidence).
  Raw statistical metrics (MAE, RMSE, R², MAPE %) and data exports (CSV)
  were deliberately left as plain numbers — they're error/ratio units
  and machine-readable data, not currency display.
- The correlation heatmap needs a genuinely diverging colormap to show
  negative vs. positive correlation, so it now uses `RdYlGn` (red→yellow→
  green) — on-theme with the neon red/amber/green palette and,
  importantly, contains no blue or purple, unlike the map used in the
  previous orange-themed pass.
- Added `tests/test_currency.py` for the new formatter.

### v1.2 — Orange/gold enterprise redesign
- Complete visual redesign around a warm orange → gold gradient system
  (`#F97316` → `#FBBF24` → `#FACC15`), applied consistently across the
  sidebar, buttons, metric cards, tabs, expanders, progress bars, page
  titles (gradient text), and a new gradient hero banner on Home.
- All charts (Matplotlib/Seaborn — still zero Plotly) restyled to match:
  a warm sequential palette for bar charts (model comparison, feature
  importance, category/monthly/quarterly/yearly sales), and a
  purple-orange diverging colormap for the correlation heatmap (a true
  diverging map is required there to show negative vs. positive
  correlation — pure orange/yellow can't represent two directions).
  `GOOD`/`BAD` semantic colors (best model, error line) were deliberately
  kept as distinct green/red rather than themed, since they're a
  correctness signal, not decoration.
- Fixed seaborn `palette=` without `hue=` deprecation warnings on all bar
  charts.
- **Found and fixed another real bug** while stress-testing the redesign
  with a full automated UI walkthrough (see below): Data Explorer's
  filter tab used a raw `df[col].dtype == object` check to decide between
  a value-multiselect and a numeric range slider. Under pandas ≥ 3.0's
  new default string dtype, that check silently fails for text/date
  columns, so filtering by the Date column crashed with
  `ValueError: could not convert string to float`. Rewritten to use the
  same `classify_column()` dtype-safety utility as the rest of the app,
  with a proper date-range slider added for datetime columns.
- Added `tests/test_visualization.py` (every chart function, including
  the empty-data edge case) and `tests/test_app_walkthrough.py` — a full
  Streamlit `AppTest` script that drives every page and every primary
  button through the real script-runner end to end, which is what caught
  the bug above.

### v1.1 — Data type safety & error handling
- **Fixed:** `TypeError: Invalid comparison between dtype=datetime64[ns] and int`
  that occurred when a datetime column was selected as the forecast target.
  Root cause: the cleaning pipeline ran a numeric comparison
  (`column < 0`) without first confirming the column was numeric.
- Added `src/dtype_utils.py` — a single source of truth for column
  classification (numeric / datetime / boolean / categorical / text /
  identifier) based on actual dtype and content, not column name guesses.
  All numeric operations (negative-value clipping, mean/median fill,
  outlier detection) are now gated behind an explicit type check.
- Added `src/errors.py` — a small exception hierarchy
  (`DatasetError`, `ColumnTypeError`, `ColumnSelectionError`,
  `InsufficientDataError`, `ForecastConfigError`, `ModelTrainingError`) so
  every pipeline stage raises a message written for a business user, not
  a stack trace.
- `app.py` now routes every pipeline call through a `run_safely()` helper:
  known errors render as a clean `st.error()`, and unexpected exceptions
  are logged in full and shown as a generic, non-technical message —
  Streamlit's raw traceback screen is never shown to the end user.
- Expanded validation: duplicate column names, infinite values, constant
  columns, high-cardinality columns, a 0–100 data quality score, and a
  detected-type table per column.
- Upload now accepts CSV, XLSX, and XLS (previously CSV only), with
  encoding fallback (UTF-8 → UTF-8-SIG → Latin-1) and file-size/extension
  validation.
- Fixed a latent bug where "Custom Forecast Horizon" could never actually
  be selected (it wasn't in the horizon options dict).
- Applied the enterprise color palette (`#2563EB` primary, `#16A34A`
  success, `#DC2626` danger, etc.) across the UI and all charts.
- Added a `pytest` suite (`tests/`) covering dtype classification, data
  cleaning/validation error paths — including a regression test that
  reproduces the exact reported bug — and modeling/forecasting input
  validation. Run with `pytest tests/ -v`.

### v1.0 — Initial end-to-end pipeline
Upload → validate → clean → engineer features → train/compare 5 models →
forecast → business insights → exports.

## Future Improvements

Deferred from this pass — flagging explicitly rather than silently dropping them:

- LightGBM, CatBoost, Extra Trees, Decision Tree, ElasticNet, Lasso, SVR
  as additional model choices.
- ARIMA / SARIMA / Exponential Smoothing / Prophet as alternative
  forecasting engines for series with strong seasonality and little
  usable tabular signal.
- Hyperparameter tuning via GridSearchCV / RandomizedSearchCV.
- Model explainability: permutation importance and (optional) SHAP.
- Dark mode toggle and a deeper visual redesign (the current pass applied
  the enterprise color palette and cleaner cards/metrics, but a full
  Power-BI-style layout overhaul is a separate, larger effort).
- Excel/PDF export of charts themselves (currently PDF export covers
  metrics + insights text, not the chart images).
- A `docs/` folder with a separate developer guide and API reference
  (currently consolidated into this README).
- UI-level (Streamlit `AppTest`) automated tests, on top of the current
  `pytest` unit tests for the `src/` pipeline logic.

- ARIMA / SARIMA / Exponential Smoothing / Prophet as alternative
  forecasting engines for series with strong seasonality and little
  usable tabular signal.
- Hyperparameter tuning via GridSearchCV / RandomizedSearchCV.
- Extra Trees, Gradient Boosting, Decision Tree, ElasticNet, Lasso, SVR as
  additional model choices.
- Learning curves and per-model training-time visualizations.
- Multi-series batch forecasting (all stores/products at once) with a
  ranked opportunity/risk table.

## Screenshots

_Add screenshots of the running app here before publishing._

## License

MIT — see [LICENSE](LICENSE).

## Author

Built as a portfolio-grade demonstration of applied ML engineering:
data validation, feature engineering, time-series forecasting, model
evaluation, and business analytics.
