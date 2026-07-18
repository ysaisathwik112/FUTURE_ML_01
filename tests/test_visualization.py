import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd

from src import visualization as viz


def _sample_df(n=120):
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    rng = np.random.default_rng(1)
    return pd.DataFrame({
        "Date": dates,
        "Sales": rng.normal(100, 20, n).clip(min=0),
        "Category": rng.choice(["Electronics", "Grocery", "Apparel"], n),
    })


def test_all_chart_functions_render_without_error():
    df = _sample_df()

    figs = []
    figs.append(viz.plot_sales_trend(df, "Date", "Sales"))

    forecast_df = pd.DataFrame({
        "Date": pd.date_range(df["Date"].max() + pd.Timedelta(days=1), periods=14),
        "Forecast": np.linspace(100, 110, 14),
        "Lower": np.linspace(90, 95, 14),
        "Upper": np.linspace(110, 125, 14),
    })
    history_df = df.rename(columns={"Sales": "Actual"})[["Date", "Actual"]]
    figs.append(viz.plot_forecast(history_df, forecast_df))
    figs.append(viz.plot_forecast_confidence(forecast_df))

    y_test = df["Sales"].values[:50]
    y_pred = y_test + np.random.default_rng(2).normal(0, 5, 50)
    figs.append(viz.plot_actual_vs_predicted(y_test, y_pred))
    figs.append(viz.plot_residuals(y_test, y_pred))

    figs.append(viz.plot_feature_importance({"lag_1": 0.4, "lag_7": 0.3, "rolling_mean_7": 0.3}))
    figs.append(viz.plot_feature_importance({}))  # empty case must not crash

    figs.append(viz.plot_model_comparison(
        ["Linear Regression", "Random Forest", "XGBoost"], [12.3, 9.8, 8.1]
    ))

    figs.append(viz.plot_monthly_sales(df, "Date", "Sales"))
    figs.append(viz.plot_quarterly_sales(df, "Date", "Sales"))
    figs.append(viz.plot_yearly_sales(df, "Date", "Sales"))
    figs.append(viz.plot_rolling_average(df, "Date", "Sales"))
    figs.append(viz.plot_demand_distribution(df, "Sales"))
    figs.append(viz.plot_sales_by_category(df, "Category", "Sales"))
    figs.append(viz.plot_correlation_heatmap(df))

    assert all(fig is not None for fig in figs)
    for fig in figs:
        matplotlib.pyplot.close(fig)
