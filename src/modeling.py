"""
Model training & evaluation.

Trains a curated set of models (kept small for the v1 end-to-end app;
more models from the full spec can be toggled on later) on a
chronological train/test split, computes a standard regression metric
suite for each, and returns everything needed to render a comparison
table, pick the best model, and persist it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from xgboost import XGBRegressor

from src.config import MIN_ROWS_TO_TRAIN, RANDOM_SEED, TEST_SPLIT_FRACTION
from src.errors import InsufficientDataError, ModelTrainingError
from src.logger import get_logger

logger = get_logger(__name__)

MODEL_REGISTRY = {
    "Linear Regression": lambda: LinearRegression(),
    "Ridge Regression": lambda: Ridge(alpha=1.0, random_state=RANDOM_SEED),
    "Random Forest": lambda: RandomForestRegressor(
        n_estimators=200, max_depth=12, random_state=RANDOM_SEED, n_jobs=-1
    ),
    "XGBoost": lambda: XGBRegressor(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        random_state=RANDOM_SEED, n_jobs=-1, verbosity=0,
    ),
    "HistGradientBoosting": lambda: HistGradientBoostingRegressor(
        max_depth=8, random_state=RANDOM_SEED
    ),
}


@dataclass
class ModelResult:
    name: str
    model: object
    mae: float
    mse: float
    rmse: float
    mape: float
    r2: float
    adjusted_r2: float
    cv_score: float
    training_time_sec: float
    inference_time_sec: float
    y_test: np.ndarray
    y_pred: np.ndarray
    feature_importances: dict[str, float] = field(default_factory=dict)


@dataclass
class TrainingReport:
    results: list[ModelResult]
    best_model_name: str
    feature_columns: list[str]
    X_train_shape: tuple
    X_test_shape: tuple


def _safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true != 0
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def _adjusted_r2(r2: float, n: int, p: int) -> float:
    if n - p - 1 <= 0:
        return r2
    return 1 - (1 - r2) * (n - 1) / (n - p - 1)


def train_and_evaluate(
    df: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    models_to_run: list[str] | None = None,
) -> TrainingReport:
    """
    Chronological (non-shuffled) train/test split — this is a time
    series, so a random split would leak future information into
    training. Trains every model in `models_to_run`, computes metrics,
    and ranks them by RMSE.
    """
    if not feature_columns:
        raise ModelTrainingError("No feature columns are available. Run Feature Engineering first.")
    if target_column not in df.columns:
        raise ModelTrainingError(f"Target column '{target_column}' is missing from the training data.")
    if not pd.api.types.is_numeric_dtype(df[target_column]):
        raise ModelTrainingError(
            f"Target column '{target_column}' is not numeric and cannot be forecasted."
        )

    models_to_run = models_to_run or list(MODEL_REGISTRY.keys())
    unknown = [m for m in models_to_run if m not in MODEL_REGISTRY]
    if unknown:
        logger.warning("Ignoring unknown model selection(s): %s", unknown)
    models_to_run = [m for m in models_to_run if m in MODEL_REGISTRY]
    if not models_to_run:
        raise ModelTrainingError("No valid models were selected. Please select at least one model.")

    working = df.dropna(subset=feature_columns + [target_column]).reset_index(drop=True)
    if len(working) < MIN_ROWS_TO_TRAIN:
        raise InsufficientDataError(
            f"Only {len(working)} usable rows remain after removing missing values "
            f"(at least {MIN_ROWS_TO_TRAIN} are needed to train reliably). Try a longer "
            "date range, fewer grouping filters, or a less granular forecast."
        )

    split_idx = int(len(working) * (1 - TEST_SPLIT_FRACTION))
    if split_idx < 10 or (len(working) - split_idx) < 5:
        raise InsufficientDataError(
            "Not enough data to create a reliable train/test split. Please provide a "
            "longer historical date range."
        )

    X = working[feature_columns]
    y = working[target_column].values

    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    logger.info(
        "Training on %d rows, testing on %d rows, %d features",
        len(X_train), len(X_test), len(feature_columns),
    )

    results: list[ModelResult] = []
    tscv = TimeSeriesSplit(n_splits=3)

    for name in models_to_run:
        if name not in MODEL_REGISTRY:
            logger.warning("Unknown model '%s' skipped", name)
            continue

        model = MODEL_REGISTRY[name]()

        try:
            start = time.perf_counter()
            model.fit(X_train, y_train)
            training_time = time.perf_counter() - start

            start = time.perf_counter()
            y_pred = model.predict(X_test)
            inference_time = time.perf_counter() - start
        except Exception as exc:
            logger.warning("Model '%s' failed to train and was skipped: %s", name, exc)
            continue

        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = float(np.sqrt(mse))
        mape = _safe_mape(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        adj_r2 = _adjusted_r2(r2, len(y_test), len(feature_columns))

        try:
            cv_scores = cross_val_score(
                MODEL_REGISTRY[name](), X_train, y_train, cv=tscv,
                scoring="neg_root_mean_squared_error", n_jobs=-1,
            )
            cv_score = float(-cv_scores.mean())
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("CV failed for %s: %s", name, exc)
            cv_score = float("nan")

        importances: dict[str, float] = {}
        if hasattr(model, "feature_importances_"):
            importances = dict(zip(feature_columns, model.feature_importances_))
        elif hasattr(model, "coef_"):
            importances = dict(zip(feature_columns, np.abs(model.coef_)))

        results.append(
            ModelResult(
                name=name, model=model, mae=mae, mse=mse, rmse=rmse, mape=mape,
                r2=r2, adjusted_r2=adj_r2, cv_score=cv_score,
                training_time_sec=training_time, inference_time_sec=inference_time,
                y_test=y_test, y_pred=y_pred, feature_importances=importances,
            )
        )
        logger.info("%s -> RMSE=%.3f R2=%.3f", name, rmse, r2)

    if not results:
        raise ModelTrainingError(
            "All selected models failed to train on this data. This usually means there "
            "are too few rows, too many missing values, or a feature column with no "
            "variation. Try adjusting your grouping filters or date range."
        )

    results.sort(key=lambda r: r.rmse)
    best_model_name = results[0].name if results else ""

    return TrainingReport(
        results=results,
        best_model_name=best_model_name,
        feature_columns=feature_columns,
        X_train_shape=X_train.shape,
        X_test_shape=X_test.shape,
    )
