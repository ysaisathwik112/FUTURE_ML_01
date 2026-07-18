"""
Feature engineering for time-series sales/demand data.

All functions operate on a dataframe that has already been aggregated
to one row per (date [+ group]) with a single numeric target column.
Lag/rolling features are computed per-group when group_columns is
provided, so a "Store A" lag never leaks into "Store B".
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.config import LAG_DAYS, ROLLING_WINDOWS
from src.logger import get_logger

logger = get_logger(__name__)


FEATURE_EXPLANATIONS: dict[str, str] = {
    "year": "Calendar year — captures long-term trend across years.",
    "quarter": "Calendar quarter (1-4) — captures coarse seasonality.",
    "month": "Calendar month (1-12) — captures monthly seasonality.",
    "week": "ISO week of year — captures weekly-level seasonality.",
    "day": "Day of month — captures start/mid/end-of-month effects.",
    "day_of_week": "Day of week (0=Monday) — captures weekday/weekend patterns.",
    "is_weekend": "1 if Saturday/Sunday — weekend demand often differs from weekdays.",
    "is_month_start": "1 if within the first 3 days of the month.",
    "is_month_end": "1 if within the last 3 days of the month.",
    "lag_": "Value of the target N days ago — the single strongest predictor for demand.",
    "rolling_mean_": "Average target over the trailing N-day window — smooths noise.",
    "rolling_median_": "Median target over the trailing N-day window — robust to spikes.",
    "rolling_std_": "Std. deviation over the trailing N-day window — captures volatility.",
    "rolling_max_": "Maximum target over the trailing N-day window.",
    "rolling_min_": "Minimum target over the trailing N-day window.",
    "cumulative_sales": "Running total of the target since the start of the series.",
    "growth_rate": "Percent change vs the previous period — captures momentum.",
    "prev_week_value": "Target value exactly 7 days earlier.",
    "prev_month_value": "Target value exactly 30 days earlier.",
    "price_diff": "Change in price vs the previous period, if a Price column exists.",
    "days_since_promotion": "Days since the last promotion, if a Promotion column exists.",
}


@dataclass
class FeatureEngineeringResult:
    df: pd.DataFrame
    feature_columns: list[str]
    explanations: dict[str, str] = field(default_factory=dict)


def _add_calendar_features(df: pd.DataFrame, date_col: str) -> list[str]:
    dt = df[date_col].dt
    df["year"] = dt.year
    df["quarter"] = dt.quarter
    df["month"] = dt.month
    df["week"] = dt.isocalendar().week.astype(int)
    df["day"] = dt.day
    df["day_of_week"] = dt.dayofweek
    df["is_weekend"] = (dt.dayofweek >= 5).astype(int)
    df["is_month_start"] = (dt.day <= 3).astype(int)
    df["is_month_end"] = (dt.day >= dt.days_in_month - 2).astype(int)
    return [
        "year", "quarter", "month", "week", "day", "day_of_week",
        "is_weekend", "is_month_start", "is_month_end",
    ]


def _add_group_aware_series_features(
    df: pd.DataFrame, target_col: str, group_columns: list[str]
) -> list[str]:
    """Lag/rolling/growth features computed within each group (or globally)."""
    cols_added: list[str] = []
    grouped = df.groupby(group_columns)[target_col] if group_columns else None

    def _get(op):
        return grouped.transform(op) if grouped is not None else op(df[target_col])

    for lag in LAG_DAYS:
        col = f"lag_{lag}"
        if group_columns:
            df[col] = df.groupby(group_columns)[target_col].shift(lag)
        else:
            df[col] = df[target_col].shift(lag)
        cols_added.append(col)

    for window in ROLLING_WINDOWS:
        shifted = (
            df.groupby(group_columns)[target_col].shift(1)
            if group_columns else df[target_col].shift(1)
        )
        # attach shifted series temporarily to compute rolling stats without leakage
        tmp_col = "_shifted_target"
        df[tmp_col] = shifted
        if group_columns:
            roll = df.groupby(group_columns)[tmp_col].rolling(window, min_periods=1)
            df[f"rolling_mean_{window}"] = roll.mean().reset_index(level=group_columns, drop=True)
            df[f"rolling_median_{window}"] = roll.median().reset_index(level=group_columns, drop=True)
            df[f"rolling_std_{window}"] = roll.std().reset_index(level=group_columns, drop=True)
            df[f"rolling_max_{window}"] = roll.max().reset_index(level=group_columns, drop=True)
            df[f"rolling_min_{window}"] = roll.min().reset_index(level=group_columns, drop=True)
        else:
            roll = df[tmp_col].rolling(window, min_periods=1)
            df[f"rolling_mean_{window}"] = roll.mean()
            df[f"rolling_median_{window}"] = roll.median()
            df[f"rolling_std_{window}"] = roll.std()
            df[f"rolling_max_{window}"] = roll.max()
            df[f"rolling_min_{window}"] = roll.min()
        df.drop(columns=[tmp_col], inplace=True)
        cols_added += [
            f"rolling_mean_{window}", f"rolling_median_{window}",
            f"rolling_std_{window}", f"rolling_max_{window}", f"rolling_min_{window}",
        ]

    # Cumulative sales & growth rate
    if group_columns:
        df["cumulative_sales"] = df.groupby(group_columns)[target_col].cumsum()
        prev = df.groupby(group_columns)[target_col].shift(1)
    else:
        df["cumulative_sales"] = df[target_col].cumsum()
        prev = df[target_col].shift(1)
    df["growth_rate"] = ((df[target_col] - prev) / prev.replace(0, np.nan)) * 100
    df["growth_rate"] = df["growth_rate"].replace([np.inf, -np.inf], np.nan)
    cols_added += ["cumulative_sales", "growth_rate"]

    # Prev week / prev month explicit values (same as lag_7 / lag_30 but kept
    # as human-readable aliases per the spec)
    df["prev_week_value"] = df[f"lag_7"] if "lag_7" in df.columns else np.nan
    df["prev_month_value"] = df[f"lag_30"] if "lag_30" in df.columns else np.nan
    cols_added += ["prev_week_value", "prev_month_value"]

    return cols_added


def _add_business_context_features(
    df: pd.DataFrame, group_columns: list[str]
) -> list[str]:
    cols_added: list[str] = []
    if "Price" in df.columns:
        if group_columns:
            df["price_diff"] = df.groupby(group_columns)["Price"].diff()
        else:
            df["price_diff"] = df["Price"].diff()
        cols_added.append("price_diff")

    if "Promotion" in df.columns:
        def _days_since_promo(promo_series: pd.Series) -> pd.Series:
            days = np.zeros(len(promo_series))
            counter = np.nan
            for i, val in enumerate(promo_series.values):
                if val == 1:
                    counter = 0
                elif counter is not np.nan and not np.isnan(counter):
                    counter += 1
                days[i] = counter if not np.isnan(counter) else -1
            return pd.Series(days, index=promo_series.index)

        if group_columns:
            df["days_since_promotion"] = df.groupby(group_columns)["Promotion"].transform(_days_since_promo)
        else:
            df["days_since_promotion"] = _days_since_promo(df["Promotion"])
        cols_added.append("days_since_promotion")

    if "Inventory" in df.columns:
        target_guess = "Units_Sold" if "Units_Sold" in df.columns else None
        if target_guess:
            df["inventory_ratio"] = df["Inventory"] / df[target_guess].replace(0, np.nan)
            df["inventory_ratio"] = df["inventory_ratio"].replace([np.inf, -np.inf], np.nan)
            cols_added.append("inventory_ratio")

    return cols_added


def engineer_features(
    df: pd.DataFrame,
    date_column: str,
    target_column: str,
    group_columns: list[str] | None = None,
) -> FeatureEngineeringResult:
    """Generate the full feature set described in the project spec."""
    group_columns = group_columns or []
    working = df.copy()
    working = working.sort_values(group_columns + [date_column] if group_columns else [date_column])
    working = working.reset_index(drop=True)

    logger.info("Engineering features (groups=%s)", group_columns)

    calendar_cols = _add_calendar_features(working, date_column)
    series_cols = _add_group_aware_series_features(working, target_column, group_columns)
    context_cols = _add_business_context_features(working, group_columns)

    feature_columns = calendar_cols + series_cols + context_cols

    explanations = {}
    for col in feature_columns:
        matched = next((v for k, v in FEATURE_EXPLANATIONS.items() if col.startswith(k)), None)
        explanations[col] = matched or "Engineered feature."

    logger.info("Generated %d features", len(feature_columns))

    return FeatureEngineeringResult(
        df=working, feature_columns=feature_columns, explanations=explanations
    )
