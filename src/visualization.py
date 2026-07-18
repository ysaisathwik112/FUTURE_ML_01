"""
Visualization utilities — Matplotlib + Seaborn only (no Plotly/Altair/
Bokeh per project requirements). Every function returns a Matplotlib
Figure so Streamlit can render it with st.pyplot(fig) and it can also
be exported as PNG.
"""

from __future__ import annotations

import matplotlib
import matplotlib.colors
import matplotlib.ticker as mticker
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.currency import format_inr_axis_tick

sns.set_theme(style="darkgrid", palette="deep", font_scale=1.0)
PRIMARY_COLOR = "#D4AF37"      # metallic gold — primary series
ACCENT_COLOR = "#FFE347"       # champagne gold — forecast/secondary series
SECONDARY_COLOR = "#C9971C"    # amber-gold — supporting bars
GOOD_COLOR = "#FFD700"         # brightest gold — signals "best/positive" semantically
BAD_COLOR = "#E85D4B"          # kept distinct warm red — signals "error/negative" semantically
WARM_SEQUENTIAL_CMAP = "YlOrBr"    # sequential charts (bars, importance) — pale gold to bronze
WARM_GRADIENT = ["#FFF4C1", "#FFD700", "#E8B923", "#C9971C", "#8C6D1F"]

DARK_BG = "#14110A"
DARK_PANEL = "#1A150C"

plt.rcParams.update({
    "figure.facecolor": DARK_BG,
    "savefig.facecolor": DARK_BG,
    "axes.facecolor": DARK_PANEL,
    "axes.edgecolor": "#4A3F26",
    "axes.titleweight": "bold",
    "axes.titlesize": 13,
    "axes.titlecolor": "#F5EFD9",
    "axes.labelsize": 11,
    "axes.labelcolor": "#D8CBA0",
    "xtick.color": "#D8CBA0",
    "ytick.color": "#D8CBA0",
    "text.color": "#F5EFD9",
    "grid.color": "#2E2818",
    "legend.labelcolor": "#F5EFD9",
    "legend.facecolor": DARK_PANEL,
    "legend.edgecolor": "#4A3F26",
    "font.family": "sans-serif",
})


def _warm_palette(n: int) -> list[str]:
    """n-color palette sampled from the gold->bronze gradient (YlOrBr),
    biased toward the brighter/mid range so bars stay visible on the
    dark background (the darkest end of YlOrBr blends into black)."""
    cmap = plt.get_cmap(WARM_SEQUENTIAL_CMAP)
    if n <= 1:
        return [PRIMARY_COLOR]
    return [matplotlib.colors.to_hex(cmap(0.10 + 0.55 * i / max(n - 1, 1))) for i in range(n)]


def _finalize(fig: plt.Figure) -> plt.Figure:
    fig.tight_layout()
    return fig


def _apply_inr_axis(ax, axis: str = "y") -> None:
    """Format an axis's tick labels as compact Indian Rupees (Lakh/Cr).
    Applied only to charts displaying the target/forecast magnitude
    directly — display formatting only, the underlying data is untouched."""
    formatter = mticker.FuncFormatter(format_inr_axis_tick)
    if axis == "y":
        ax.yaxis.set_major_formatter(formatter)
    else:
        ax.xaxis.set_major_formatter(formatter)


def plot_sales_trend(df: pd.DataFrame, date_col: str, target_col: str, title: str = "Sales Trend") -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(df[date_col], df[target_col], color=PRIMARY_COLOR, linewidth=1.4)
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel(f"{target_col} (₹)")
    _apply_inr_axis(ax, "y")
    fig.autofmt_xdate()
    return _finalize(fig)


def plot_forecast(
    history_df: pd.DataFrame, forecast_df: pd.DataFrame, title: str = "Forecast"
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(history_df["Date"], history_df["Actual"], color=PRIMARY_COLOR,
            linewidth=1.2, label="Historical")
    ax.plot(forecast_df["Date"], forecast_df["Forecast"], color=ACCENT_COLOR,
            linewidth=1.6, linestyle="--", label="Forecast")
    if "Lower" in forecast_df and "Upper" in forecast_df:
        ax.fill_between(forecast_df["Date"], forecast_df["Lower"], forecast_df["Upper"],
                         color=ACCENT_COLOR, alpha=0.15, label="95% Confidence")
    ax.axvline(forecast_df["Date"].iloc[0], color="gray", linestyle=":", linewidth=1)
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Value (₹)")
    _apply_inr_axis(ax, "y")
    ax.legend(frameon=False)
    fig.autofmt_xdate()
    return _finalize(fig)




def plot_actual_vs_predicted(y_test: np.ndarray, y_pred: np.ndarray, title: str = "Actual vs Predicted") -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(y_test, y_pred, alpha=0.4, color=PRIMARY_COLOR, s=18, edgecolor="none")
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax.plot(lims, lims, color=BAD_COLOR, linestyle="--", linewidth=1.2, label="Perfect Prediction")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title(title)
    ax.legend(frameon=False)
    return _finalize(fig)


def plot_residuals(y_test: np.ndarray, y_pred: np.ndarray, title: str = "Residual Analysis") -> plt.Figure:
    residuals = y_test - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].scatter(y_pred, residuals, alpha=0.4, color=PRIMARY_COLOR, s=18, edgecolor="none")
    axes[0].axhline(0, color=BAD_COLOR, linestyle="--", linewidth=1.2)
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Residual")
    axes[0].set_title("Residuals vs Predicted")

    sns.histplot(residuals, kde=True, ax=axes[1], color=PRIMARY_COLOR)
    axes[1].set_title("Prediction Error Distribution")
    axes[1].set_xlabel("Residual")

    fig.suptitle(title, y=1.03, fontweight="bold")
    return _finalize(fig)


def plot_feature_importance(importances: dict[str, float], top_n: int = 15, title: str = "Feature Importance") -> plt.Figure:
    items = sorted(importances.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
    if not items:
        fig, ax = plt.subplots(figsize=(8, 2))
        ax.text(0.5, 0.5, "No feature importances available for this model.",
                ha="center", va="center", color=PRIMARY_COLOR, fontsize=11)
        ax.axis("off")
        return _finalize(fig)
    labels, values = zip(*items)
    fig, ax = plt.subplots(figsize=(8, max(3, 0.35 * len(labels))))
    colors = list(reversed(_warm_palette(len(labels))))
    sns.barplot(x=list(values), y=list(labels), ax=ax, palette=colors, hue=list(labels),
                legend=False, orient="h")
    ax.set_title(title)
    ax.set_xlabel("Importance")
    return _finalize(fig)


def plot_model_comparison(model_names: list[str], rmse_values: list[float], title: str = "Model Comparison (RMSE, lower is better)") -> plt.Figure:
    order = np.argsort(rmse_values)
    names_sorted = [model_names[i] for i in order]
    values_sorted = [rmse_values[i] for i in order]
    colors = [GOOD_COLOR if i == 0 else c for i, c in enumerate(_warm_palette(len(names_sorted)))]
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(x=values_sorted, y=names_sorted, hue=names_sorted, palette=colors,
                legend=False, ax=ax, orient="h")
    ax.set_title(title)
    ax.set_xlabel("RMSE")
    return _finalize(fig)


def plot_monthly_sales(df: pd.DataFrame, date_col: str, target_col: str) -> plt.Figure:
    monthly = df.set_index(date_col)[target_col].resample("ME").sum()
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(monthly.index, monthly.values, width=20, color=_warm_palette(len(monthly)))
    ax.set_title("Monthly Sales")
    ax.set_xlabel("Month")
    ax.set_ylabel(f"{target_col} (₹)")
    _apply_inr_axis(ax, "y")
    fig.autofmt_xdate()
    return _finalize(fig)


def plot_quarterly_sales(df: pd.DataFrame, date_col: str, target_col: str) -> plt.Figure:
    quarterly = df.set_index(date_col)[target_col].resample("QE").sum()
    labels = [f"{d.year} Q{d.quarter}" for d in quarterly.index]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(labels, quarterly.values, color=_warm_palette(len(labels)))
    ax.set_title("Quarterly Sales")
    ax.set_ylabel(f"{target_col} (₹)")
    _apply_inr_axis(ax, "y")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    return _finalize(fig)


def plot_yearly_sales(df: pd.DataFrame, date_col: str, target_col: str) -> plt.Figure:
    yearly = df.set_index(date_col)[target_col].resample("YE").sum()
    labels = [str(d.year) for d in yearly.index]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(labels, yearly.values, color=_warm_palette(len(labels)))
    ax.set_title("Yearly Sales")
    ax.set_ylabel(f"{target_col} (₹)")
    _apply_inr_axis(ax, "y")
    return _finalize(fig)


def plot_rolling_average(df: pd.DataFrame, date_col: str, target_col: str, window: int = 30) -> plt.Figure:
    rolling = df.set_index(date_col)[target_col].rolling(window).mean()
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(df[date_col], df[target_col], color="#4A4F49", linewidth=0.8, label="Daily")
    ax.plot(df[date_col], rolling.values, color=PRIMARY_COLOR, linewidth=1.8, label=f"{window}-Day Rolling Avg")
    ax.set_title(f"{window}-Day Rolling Average")
    ax.set_ylabel("₹")
    _apply_inr_axis(ax, "y")
    ax.legend(frameon=False)
    fig.autofmt_xdate()
    return _finalize(fig)


def plot_demand_distribution(df: pd.DataFrame, target_col: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(df[target_col], kde=True, ax=ax, color=PRIMARY_COLOR)
    ax.set_title("Demand Distribution")
    ax.set_xlabel(f"{target_col} (₹)")
    _apply_inr_axis(ax, "x")
    return _finalize(fig)


def plot_sales_by_category(df: pd.DataFrame, category_col: str, target_col: str) -> plt.Figure:
    agg = df.groupby(category_col)[target_col].sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = _warm_palette(len(agg))
    sns.barplot(x=agg.values, y=agg.index, hue=agg.index, palette=colors,
                legend=False, ax=ax, orient="h")
    ax.set_title(f"Sales by {category_col}")
    ax.set_xlabel(f"{target_col} (₹)")
    _apply_inr_axis(ax, "x")
    return _finalize(fig)


def plot_correlation_heatmap(df: pd.DataFrame, columns: list[str] | None = None) -> plt.Figure:
    numeric_df = df.select_dtypes(include=[np.number])
    if columns:
        numeric_df = numeric_df[[c for c in columns if c in numeric_df.columns]]
    corr = numeric_df.corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    # RdYlGn: neon-red = negative correlation, neon-green = positive — a
    # diverging colormap is required here (correlation has two directions).
    # This keeps the palette on-theme (red/amber/green) with no blue/purple.
    sns.heatmap(
        corr, cmap="RdYlGn", center=0, annot=False, ax=ax, linewidths=0.5,
        linecolor=DARK_BG, cbar_kws={"label": "Correlation"},
    )
    ax.set_title("Correlation Heatmap")
    return _finalize(fig)


def plot_forecast_confidence(forecast_df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(forecast_df["Date"], forecast_df["Forecast"], color=PRIMARY_COLOR, linewidth=1.6)
    ax.fill_between(forecast_df["Date"], forecast_df["Lower"], forecast_df["Upper"],
                     color=ACCENT_COLOR, alpha=0.3)
    ax.set_ylabel("₹")
    _apply_inr_axis(ax, "y")
    ax.set_title("Forecast Confidence Interval")
    fig.autofmt_xdate()
    return _finalize(fig)
