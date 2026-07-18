"""
Recursive forecasting.

Given a trained sklearn-compatible regressor and the historical,
feature-engineered dataframe it was trained on, produces a forecast
for the next N days by iteratively:
  1. Appending a new future row with known calendar features.
  2. Recomputing lag/rolling features using previously *predicted*
     values as history.
  3. Predicting the next value.
  4. Repeating.

This is the standard approach for turning a tabular ML regressor into
a multi-step time-series forecaster.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import LAG_DAYS, ROLLING_WINDOWS
from src.errors import ForecastConfigError, InsufficientDataError
from src.logger import get_logger

logger = get_logger(__name__)

MAX_HORIZON_DAYS = 730
MIN_HISTORY_ROWS = 14


@dataclass
class ForecastResult:
    forecast_df: pd.DataFrame  # columns: Date, Forecast, Lower, Upper
    history_df: pd.DataFrame   # tail of history used, for plotting continuity


def _add_calendar_features_for_date(row: dict, date: pd.Timestamp) -> None:
    row["year"] = date.year
    row["quarter"] = date.quarter
    row["month"] = date.month
    row["week"] = int(date.isocalendar().week)
    row["day"] = date.day
    row["day_of_week"] = date.dayofweek
    row["is_weekend"] = int(date.dayofweek >= 5)
    row["is_month_start"] = int(date.day <= 3)
    row["is_month_end"] = int(date.day >= date.days_in_month - 2)


def recursive_forecast(
    model,
    history_df: pd.DataFrame,
    date_column: str,
    target_column: str,
    feature_columns: list[str],
    horizon_days: int,
    residual_std: float | None = None,
) -> ForecastResult:
    """
    Assumes `history_df` is a single, already group-filtered time
    series sorted by date (one row per day, no cross-group mixing).
    """
    if horizon_days is None or horizon_days < 1:
        raise ForecastConfigError("Forecast horizon must be at least 1 day.")
    if horizon_days > MAX_HORIZON_DAYS:
        raise ForecastConfigError(f"Forecast horizon cannot exceed {MAX_HORIZON_DAYS} days.")
    if history_df is None or history_df.empty:
        raise InsufficientDataError("No historical data is available to forecast from.")
    if len(history_df) < MIN_HISTORY_ROWS:
        raise InsufficientDataError(
            f"Only {len(history_df)} historical data points are available "
            f"(at least {MIN_HISTORY_ROWS} are recommended for a stable forecast)."
        )
    if target_column not in history_df.columns:
        raise ForecastConfigError(f"Target column '{target_column}' not found in the historical data.")

    history = history_df.sort_values(date_column).reset_index(drop=True).copy()
    series = history[target_column].tolist()
    last_date = history[date_column].max()

    has_price = "Price" in history.columns
    has_promo = "Promotion" in history.columns
    last_price = history["Price"].iloc[-1] if has_price else None
    days_since_promo = None
    if has_promo:
        days_since_promo = (
            0 if history["Promotion"].iloc[-1] == 1 else
            (history.get("days_since_promotion", pd.Series([np.nan])).iloc[-1])
        )

    future_rows = []

    for step in range(1, horizon_days + 1):
        future_date = last_date + pd.Timedelta(days=step)
        row: dict = {}
        _add_calendar_features_for_date(row, future_date)

        # Lag features come straight from the (growing) series history
        for lag in LAG_DAYS:
            idx = len(series) - lag
            row[f"lag_{lag}"] = series[idx] if idx >= 0 else np.nan

        # Rolling stats over the trailing window of the series so far
        for window in ROLLING_WINDOWS:
            window_slice = series[-window:] if len(series) >= 1 else []
            if window_slice:
                arr = np.array(window_slice, dtype=float)
                row[f"rolling_mean_{window}"] = float(np.mean(arr))
                row[f"rolling_median_{window}"] = float(np.median(arr))
                row[f"rolling_std_{window}"] = float(np.std(arr)) if len(arr) > 1 else 0.0
                row[f"rolling_max_{window}"] = float(np.max(arr))
                row[f"rolling_min_{window}"] = float(np.min(arr))
            else:
                for stat in ("mean", "median", "std", "max", "min"):
                    row[f"rolling_{stat}_{window}"] = np.nan

        prev_value = series[-1] if series else np.nan
        row["cumulative_sales"] = (history[target_column].sum() if step == 1
                                    else future_rows[-1]["cumulative_sales"]) + (prev_value if step > 1 else 0)
        if step == 1:
            row["cumulative_sales"] = history[target_column].sum()
        row["growth_rate"] = 0.0
        row["prev_week_value"] = row.get("lag_7", np.nan)
        row["prev_month_value"] = row.get("lag_30", np.nan)

        if has_price:
            row["price_diff"] = 0.0
        if has_promo:
            row["days_since_promotion"] = (
                (days_since_promo + 1) if days_since_promo is not None else -1
            )
            days_since_promo = row["days_since_promotion"]

        # Fill any engineered feature the model expects but we didn't
        # compute here (keeps predict() from crashing on schema drift).
        for col in feature_columns:
            if col not in row:
                row[col] = history[col].iloc[-1] if col in history.columns else 0.0

        X_future = pd.DataFrame([row])[feature_columns].ffill(axis=0)
        X_future = X_future.fillna(0)
        try:
            prediction = float(model.predict(X_future)[0])
        except Exception as exc:
            raise ForecastConfigError(
                "The trained model could not generate a forecast for this data. "
                "This can happen if the forecast granularity doesn't match what the "
                "model was trained on — try retraining after selecting your filters."
            ) from exc
        prediction = max(0.0, prediction)  # sales/demand can't be negative

        row["Forecast"] = prediction
        row[date_column] = future_date
        future_rows.append(row)
        series.append(prediction)

    forecast_df = pd.DataFrame(future_rows)[[date_column, "Forecast"]].rename(
        columns={date_column: "Date"}
    )

    if residual_std is not None and residual_std > 0:
        forecast_df["Lower"] = (forecast_df["Forecast"] - 1.96 * residual_std).clip(lower=0)
        forecast_df["Upper"] = forecast_df["Forecast"] + 1.96 * residual_std
    else:
        forecast_df["Lower"] = forecast_df["Forecast"]
        forecast_df["Upper"] = forecast_df["Forecast"]

    logger.info("Generated %d-day recursive forecast", horizon_days)

    return ForecastResult(
        forecast_df=forecast_df,
        history_df=history[[date_column, target_column]].rename(
            columns={date_column: "Date", target_column: "Actual"}
        ),
    )
