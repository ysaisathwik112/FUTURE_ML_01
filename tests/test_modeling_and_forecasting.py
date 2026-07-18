import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import pytest

from src.errors import ForecastConfigError, InsufficientDataError, ModelTrainingError
from src.forecasting import recursive_forecast
from src.modeling import train_and_evaluate


def _tiny_feature_df(n=5):
    dates = pd.date_range("2024-01-01", periods=n)
    return pd.DataFrame({
        "Date": dates,
        "Units_Sold": np.arange(n, dtype=float),
        "lag_1": np.arange(n, dtype=float),
    })


def test_train_and_evaluate_raises_on_insufficient_rows():
    df = _tiny_feature_df(n=5)
    with pytest.raises(InsufficientDataError):
        train_and_evaluate(df, feature_columns=["lag_1"], target_column="Units_Sold",
                            models_to_run=["Linear Regression"])


def test_train_and_evaluate_raises_on_missing_target():
    df = _tiny_feature_df(n=100)
    with pytest.raises(ModelTrainingError):
        train_and_evaluate(df, feature_columns=["lag_1"], target_column="Nonexistent",
                            models_to_run=["Linear Regression"])


def test_train_and_evaluate_raises_on_no_feature_columns():
    df = _tiny_feature_df(n=100)
    with pytest.raises(ModelTrainingError):
        train_and_evaluate(df, feature_columns=[], target_column="Units_Sold",
                            models_to_run=["Linear Regression"])


def test_recursive_forecast_raises_on_invalid_horizon():
    class DummyModel:
        def predict(self, X):
            return np.zeros(len(X))

    df = pd.DataFrame({
        "Date": pd.date_range("2024-01-01", periods=20),
        "Units_Sold": np.arange(20, dtype=float),
    })
    with pytest.raises(ForecastConfigError):
        recursive_forecast(
            DummyModel(), df, date_column="Date", target_column="Units_Sold",
            feature_columns=[], horizon_days=0,
        )


def test_recursive_forecast_raises_on_insufficient_history():
    class DummyModel:
        def predict(self, X):
            return np.zeros(len(X))

    df = pd.DataFrame({
        "Date": pd.date_range("2024-01-01", periods=3),
        "Units_Sold": [1.0, 2.0, 3.0],
    })
    with pytest.raises(InsufficientDataError):
        recursive_forecast(
            DummyModel(), df, date_column="Date", target_column="Units_Sold",
            feature_columns=[], horizon_days=7,
        )
