"""
Business insight generation.

Translates raw aggregates and forecast output into short, plain-
language statements a non-technical stakeholder can act on.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.currency import format_inr_compact
from src.logger import get_logger

logger = get_logger(__name__)


@dataclass
class BusinessInsights:
    headline_metrics: dict[str, str]
    top_performers: list[str]
    declining_items: list[str]
    seasonal_notes: list[str]
    promotion_impact: str | None
    inventory_notes: list[str]
    recommendations: list[str]


def _format_currency(value: float) -> str:
    return format_inr_compact(value)


def generate_insights(
    df: pd.DataFrame,
    date_col: str,
    target_col: str,
    forecast_df: pd.DataFrame | None = None,
    category_col: str | None = None,
    region_col: str | None = None,
    promotion_col: str | None = None,
    inventory_col: str | None = None,
) -> BusinessInsights:
    logger.info("Generating business insights")

    total_value = df[target_col].sum()
    avg_daily = df.groupby(date_col)[target_col].sum().mean()
    recent_window = df[df[date_col] >= df[date_col].max() - pd.Timedelta(days=30)]
    prior_window = df[
        (df[date_col] < df[date_col].max() - pd.Timedelta(days=30))
        & (df[date_col] >= df[date_col].max() - pd.Timedelta(days=60))
    ]
    recent_total = recent_window[target_col].sum()
    prior_total = prior_window[target_col].sum() if not prior_window.empty else np.nan
    momentum = (
        ((recent_total - prior_total) / prior_total * 100) if prior_total and prior_total > 0 else None
    )

    headline = {
        "Total (period)": _format_currency(total_value),
        "Average Daily": _format_currency(avg_daily),
        "Last 30 Days": _format_currency(recent_total),
    }
    if momentum is not None:
        direction = "up" if momentum >= 0 else "down"
        headline["30-Day Momentum"] = f"{direction} {abs(momentum):.1f}% vs prior 30 days"

    if forecast_df is not None and not forecast_df.empty:
        expected_next = forecast_df["Forecast"].sum()
        headline[f"Forecasted Next {len(forecast_df)} Days"] = _format_currency(expected_next)

    top_performers: list[str] = []
    declining_items: list[str] = []
    for group_col, label in [(category_col, "category"), (region_col, "region")]:
        if not group_col or group_col not in df.columns:
            continue
        grouped = df.groupby(group_col)[target_col].sum().sort_values(ascending=False)
        if len(grouped) == 0:
            continue
        top = grouped.index[0]
        top_performers.append(
            f"{top} is the strongest performing {label}, contributing "
            f"{grouped.iloc[0] / grouped.sum() * 100:.1f}% of total {target_col.lower()}."
        )
        if len(grouped) > 1:
            trailing = grouped.index[-1]
            declining_items.append(
                f"{trailing} is the weakest performing {label} and may need "
                "a pricing, marketing, or assortment review."
            )

    seasonal_notes: list[str] = []
    monthly = df.groupby(df[date_col].dt.month)[target_col].mean()
    if not monthly.empty:
        peak_month = monthly.idxmax()
        low_month = monthly.idxmin()
        month_names = [
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December",
        ]
        seasonal_notes.append(
            f"{month_names[peak_month - 1]} is historically the strongest month; "
            f"{month_names[low_month - 1]} is historically the weakest."
        )
    weekend_avg = df[df[date_col].dt.dayofweek >= 5][target_col].mean()
    weekday_avg = df[df[date_col].dt.dayofweek < 5][target_col].mean()
    if weekend_avg and weekday_avg:
        if weekend_avg > weekday_avg:
            seasonal_notes.append(
                f"Weekend demand runs {((weekend_avg / weekday_avg) - 1) * 100:.1f}% "
                "higher than weekdays on average."
            )
        else:
            seasonal_notes.append(
                f"Weekday demand runs {((weekday_avg / weekend_avg) - 1) * 100:.1f}% "
                "higher than weekends on average."
            )

    promotion_impact = None
    if promotion_col and promotion_col in df.columns:
        promo_avg = df[df[promotion_col] == 1][target_col].mean()
        non_promo_avg = df[df[promotion_col] == 0][target_col].mean()
        if non_promo_avg and not np.isnan(promo_avg):
            lift = (promo_avg / non_promo_avg - 1) * 100
            promotion_impact = (
                f"Promotions lift average demand by {lift:.1f}% "
                "compared to non-promotional periods."
            )

    inventory_notes: list[str] = []
    if inventory_col and inventory_col in df.columns:
        ratio = df[inventory_col].sum() / max(df[target_col].sum(), 1)
        if ratio > 3:
            inventory_notes.append(
                "Inventory levels are running high relative to demand — "
                "consider reducing reorder quantities to free up working capital."
            )
        elif ratio < 1.2:
            inventory_notes.append(
                "Inventory levels are running tight relative to demand — "
                "there is elevated risk of stockouts if demand spikes."
            )
        else:
            inventory_notes.append("Inventory levels appear well balanced against current demand.")

    recommendations: list[str] = []
    if momentum is not None and momentum < 0:
        recommendations.append(
            "Recent demand has softened month-over-month — investigate pricing, "
            "competitive activity, or reduced marketing spend as possible causes."
        )
    if promotion_impact and "lift" in promotion_impact:
        recommendations.append(
            "Given the measured promotional lift, consider timing future "
            "promotions ahead of historically weak periods to smooth demand."
        )
    if forecast_df is not None and not forecast_df.empty:
        trend = forecast_df["Forecast"].iloc[-1] - forecast_df["Forecast"].iloc[0]
        if trend > 0:
            recommendations.append(
                "The forecast shows an upward trend — ensure inventory and "
                "staffing plans scale accordingly."
            )
        else:
            recommendations.append(
                "The forecast shows a flat-to-declining trend — review demand-"
                "generation plans for the upcoming period."
            )
    if not recommendations:
        recommendations.append("No material risks detected in the current data window.")

    return BusinessInsights(
        headline_metrics=headline,
        top_performers=top_performers,
        declining_items=declining_items,
        seasonal_notes=seasonal_notes,
        promotion_impact=promotion_impact,
        inventory_notes=inventory_notes,
        recommendations=recommendations,
    )
