"""
Data validation utilities.

Runs a set of diagnostic checks on a freshly uploaded dataset so the
user can see data-quality issues (missing values, duplicates, bad
dtypes, invalid dates, outliers, infinite values, constant columns,
high-cardinality columns, duplicate column names) before anything is
cleaned or trained on it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.config import OPTIONAL_GROUP_COLUMNS, TARGET_CANDIDATES
from src.dtype_utils import (
    ColumnType,
    classify_dataframe,
    detect_constant_columns,
    detect_duplicate_column_names,
    detect_high_cardinality_columns,
    detect_infinite_values,
)
from src.errors import DatasetError
from src.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ValidationReport:
    n_rows: int
    n_cols: int
    missing_by_column: pd.Series
    duplicate_rows: int
    dtypes: pd.Series
    column_types: dict[str, str]
    summary_stats: pd.DataFrame
    invalid_dates: int
    date_column: str | None
    detected_target: str | None
    detected_group_columns: list[str] = field(default_factory=list)
    outliers_by_column: dict[str, int] = field(default_factory=dict)
    infinite_by_column: dict[str, int] = field(default_factory=dict)
    constant_columns: list[str] = field(default_factory=list)
    high_cardinality_columns: list[str] = field(default_factory=list)
    duplicate_column_names: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    data_quality_score: float = 100.0


def _detect_date_column(df: pd.DataFrame, column_types: dict[str, ColumnType]) -> str | None:
    # Prefer an actual detected DATETIME column over a name-based guess.
    datetime_cols = [c for c, t in column_types.items() if t == ColumnType.DATETIME]
    name_matches = [c for c in df.columns if "date" in c.lower()]
    for candidate in name_matches:
        if candidate in datetime_cols:
            return candidate
    if datetime_cols:
        return datetime_cols[0]
    return name_matches[0] if name_matches else None


def _detect_target_column(df: pd.DataFrame, column_types: dict[str, ColumnType]) -> str | None:
    numeric_cols = [c for c, t in column_types.items() if t == ColumnType.NUMERIC]
    for candidate in TARGET_CANDIDATES:
        for col in numeric_cols:
            if col.lower() == candidate.lower():
                return col
    return numeric_cols[0] if numeric_cols else None


def _detect_group_columns(df: pd.DataFrame) -> list[str]:
    found = []
    for candidate in OPTIONAL_GROUP_COLUMNS:
        for col in df.columns:
            if col.lower() == candidate.lower():
                found.append(col)
    return found


def _count_outliers_iqr(series: pd.Series) -> int:
    clean = series.dropna()
    if clean.empty:
        return 0
    q1, q3 = clean.quantile([0.25, 0.75])
    iqr = q3 - q1
    if iqr == 0:
        return 0
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return int(((clean < lower) | (clean > upper)).sum())


def _compute_quality_score(
    n_rows: int, n_cols: int, missing_total: int, duplicate_rows: int,
    invalid_dates: int, infinite_total: int, n_warnings: int,
) -> float:
    """A simple, transparent 0-100 heuristic — not a statistical guarantee,
    just a fast at-a-glance signal for the dashboard."""
    total_cells = max(n_rows * n_cols, 1)
    penalty = 0.0
    penalty += min(40.0, 100.0 * missing_total / total_cells)
    penalty += min(20.0, 100.0 * duplicate_rows / max(n_rows, 1))
    penalty += min(15.0, 100.0 * invalid_dates / max(n_rows, 1))
    penalty += min(15.0, 5.0 * (infinite_total > 0))
    penalty += min(10.0, 2.0 * n_warnings)
    return round(max(0.0, 100.0 - penalty), 1)


def validate_dataset(df: pd.DataFrame) -> ValidationReport:
    """Profile a raw uploaded dataframe and return a ValidationReport.

    Raises DatasetError with a friendly message if the dataframe itself
    is unusable (None, empty, or has no columns).
    """
    if df is None:
        raise DatasetError("No data was loaded. Please upload a file.")
    if df.shape[1] == 0:
        raise DatasetError("The uploaded file has no columns. Please check the file and try again.")
    if df.empty:
        raise DatasetError("The uploaded file has no rows. Please upload a file that contains data.")

    logger.info("Validating dataset with shape %s", df.shape)
    warnings: list[str] = []

    duplicate_col_names = detect_duplicate_column_names(df)
    if duplicate_col_names:
        warnings.append(
            f"Duplicate column names found: {', '.join(duplicate_col_names)}. "
            "This can cause incorrect column selection — consider renaming them."
        )

    column_types = classify_dataframe(df)
    date_col = _detect_date_column(df, column_types)
    target_col = _detect_target_column(df, column_types)
    group_cols = _detect_group_columns(df)

    invalid_dates = 0
    if date_col is not None:
        parsed = pd.to_datetime(df[date_col], errors="coerce")
        invalid_dates = int(parsed.isna().sum() - df[date_col].isna().sum())
        if invalid_dates > 0:
            warnings.append(
                f"{invalid_dates} rows have a date value in '{date_col}' "
                "that could not be parsed."
            )
    else:
        warnings.append("No date column detected. Time-based features will be limited.")

    if target_col is None:
        warnings.append(
            "No numeric target column (Sales/Revenue/Units_Sold) detected. "
            "Please select one manually."
        )

    outliers = {}
    for position, col in enumerate(df.columns):
        series = df.iloc[:, position]
        if pd.api.types.is_numeric_dtype(series):
            outliers[col] = _count_outliers_iqr(series)
    infinite_by_column = detect_infinite_values(df)
    if infinite_by_column:
        warnings.append(
            f"Infinite values found in: {', '.join(infinite_by_column.keys())}."
        )

    constant_columns = detect_constant_columns(df)
    if constant_columns:
        warnings.append(
            f"Constant columns (no variation, not useful for modeling): {', '.join(constant_columns)}."
        )

    high_cardinality_columns = detect_high_cardinality_columns(df)
    if high_cardinality_columns:
        warnings.append(
            f"High-cardinality columns (mostly unique values, likely identifiers): "
            f"{', '.join(high_cardinality_columns)}."
        )

    duplicate_rows = int(df.duplicated().sum())
    if duplicate_rows > 0:
        warnings.append(f"{duplicate_rows} exact duplicate rows found.")

    missing = df.isna().sum()
    if missing.sum() > 0:
        pct = round(100 * missing.sum() / (df.shape[0] * df.shape[1]), 2)
        warnings.append(f"Dataset contains missing values ({pct}% of all cells).")

    quality_score = _compute_quality_score(
        n_rows=df.shape[0], n_cols=df.shape[1], missing_total=int(missing.sum()),
        duplicate_rows=duplicate_rows, invalid_dates=invalid_dates,
        infinite_total=sum(infinite_by_column.values()), n_warnings=len(warnings),
    )

    report = ValidationReport(
        n_rows=df.shape[0],
        n_cols=df.shape[1],
        missing_by_column=missing,
        duplicate_rows=duplicate_rows,
        dtypes=df.dtypes,
        column_types={c: t.value for c, t in column_types.items()},
        summary_stats=df.describe(include="all").transpose(),
        invalid_dates=invalid_dates,
        date_column=date_col,
        detected_target=target_col,
        detected_group_columns=group_cols,
        outliers_by_column=outliers,
        infinite_by_column=infinite_by_column,
        constant_columns=constant_columns,
        high_cardinality_columns=high_cardinality_columns,
        duplicate_column_names=duplicate_col_names,
        warnings=warnings,
        data_quality_score=quality_score,
    )
    logger.info("Validation complete: %d warnings raised, quality score=%.1f", len(warnings), quality_score)
    return report
