"""
Robust column type classification.

This is the single source of truth for "what kind of column is this"
across the app. Every module that needs to decide whether it's safe to
run a numeric comparison, a datetime operation, or a categorical
operation should classify the column here first, instead of assuming
based on column name or position.

Classifying by name (e.g. "if 'date' in col.lower()") is fragile — a
column named "Date" that got loaded as an object/string, or a numeric
column that happens to be named "Region_Code", will silently break
downstream math. This module inspects actual dtype and content.
"""

from __future__ import annotations

from enum import Enum

import numpy as np
import pandas as pd


class ColumnType(str, Enum):
    NUMERIC = "numeric"
    DATETIME = "datetime"
    BOOLEAN = "boolean"
    CATEGORICAL = "categorical"
    TEXT = "text"
    IDENTIFIER = "identifier"


import re

CATEGORICAL_UNIQUE_RATIO_THRESHOLD = 0.5
IDENTIFIER_UNIQUE_RATIO_THRESHOLD = 0.95
MAX_CATEGORICAL_TEXT_LENGTH = 40
_ID_NAME_PATTERN = re.compile(r"(^id$|_id$|^id_|^index$|_index$|^key$|_key$|^uuid$|_uuid$)", re.IGNORECASE)


def _looks_like_numeric_identifier(series: pd.Series) -> bool:
    """
    A numeric column is only treated as an identifier if it has strong,
    specific evidence of being one — high uniqueness alone is NOT enough,
    since legitimate measures (Revenue, Price, a fine-grained Units_Sold
    series) are often almost entirely unique too. We require either an
    id-like column name, or an integer sequence that increments by
    (approximately) a constant step, the classic auto-increment pattern.
    """
    non_null = series.dropna()
    if len(non_null) <= 20:
        return False
    unique_ratio = non_null.nunique() / len(non_null)
    if unique_ratio <= IDENTIFIER_UNIQUE_RATIO_THRESHOLD:
        return False

    name = series.name
    if name and _ID_NAME_PATTERN.search(str(name)):
        return True

    if pd.api.types.is_integer_dtype(series):
        diffs = non_null.reset_index(drop=True).diff().dropna()
        if not diffs.empty and diffs.eq(diffs.iloc[0]).mean() > 0.98 and diffs.iloc[0] != 0:
            return True

    return False


def classify_column(series: pd.Series) -> ColumnType:
    """Classify a single column into a ColumnType based on actual dtype/content."""
    non_null = series.dropna()

    if pd.api.types.is_bool_dtype(series):
        return ColumnType.BOOLEAN

    if pd.api.types.is_datetime64_any_dtype(series):
        return ColumnType.DATETIME

    if pd.api.types.is_numeric_dtype(series):
        if _looks_like_numeric_identifier(series):
            return ColumnType.IDENTIFIER
        return ColumnType.NUMERIC

    if non_null.empty:
        return ColumnType.TEXT

    # Try a strict datetime parse for object/string columns that look like
    # dates but weren't loaded with a datetime dtype (very common with CSV
    # uploads, and also true of pandas >= 3.0's default StringDtype for
    # text columns — so we don't gate this on `series.dtype == object`).
    sample = non_null.astype(str).head(50)
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    if parsed.notna().mean() > 0.9:
        return ColumnType.DATETIME

    unique_ratio = non_null.nunique() / len(non_null)
    avg_len = non_null.astype(str).str.len().mean()

    name = series.name
    if name and _ID_NAME_PATTERN.search(str(name)) and unique_ratio > 0.5:
        return ColumnType.IDENTIFIER
    if unique_ratio > IDENTIFIER_UNIQUE_RATIO_THRESHOLD and len(non_null) > 20:
        return ColumnType.IDENTIFIER
    if unique_ratio <= CATEGORICAL_UNIQUE_RATIO_THRESHOLD and avg_len <= MAX_CATEGORICAL_TEXT_LENGTH:
        return ColumnType.CATEGORICAL
    return ColumnType.TEXT


def classify_dataframe(df: pd.DataFrame) -> dict[str, ColumnType]:
    """Classify every column in a dataframe. Safe to call on any dataframe,
    including one with duplicate column labels (pandas allows these, but
    `df[col]` returns a DataFrame instead of a Series in that case — we
    classify each duplicate occurrence positionally instead of crashing)."""
    result: dict[str, ColumnType] = {}
    for position, col in enumerate(df.columns):
        selected = df.iloc[:, position]
        result[col] = classify_column(selected)
    return result


def is_safe_for_numeric_ops(series: pd.Series) -> bool:
    """True only for columns where mean/median/std/negative-checks/scaling are meaningful."""
    return classify_column(series) == ColumnType.NUMERIC


def is_safe_for_datetime_ops(series: pd.Series) -> bool:
    """True only for columns where date parsing/extraction is meaningful."""
    ctype = classify_column(series)
    return ctype == ColumnType.DATETIME


def coerce_to_numeric_safe(series: pd.Series) -> pd.Series:
    """
    Best-effort coercion to numeric that never raises. Non-numeric,
    non-coercible columns are returned unchanged so the caller can
    detect the failure via is_safe_for_numeric_ops before using it.
    """
    if pd.api.types.is_numeric_dtype(series):
        return series
    coerced = pd.to_numeric(series, errors="coerce")
    # Only accept the coercion if it didn't destroy most of the data
    if coerced.notna().mean() >= 0.9 * series.notna().mean() if series.notna().mean() > 0 else False:
        return coerced
    return series


def detect_infinite_values(df: pd.DataFrame) -> dict[str, int]:
    """Count +/-inf values per numeric column."""
    counts: dict[str, int] = {}
    for position, col in enumerate(df.columns):
        series = df.iloc[:, position]
        if pd.api.types.is_numeric_dtype(series):
            n_inf = int(np.isinf(series.to_numpy(dtype=float, na_value=0.0)).sum())
            if n_inf:
                counts[col] = n_inf
    return counts


def detect_constant_columns(df: pd.DataFrame) -> list[str]:
    """Columns with a single unique value (zero variance) — not useful for modeling."""
    flagged = []
    for position, col in enumerate(df.columns):
        if df.iloc[:, position].nunique(dropna=True) <= 1:
            flagged.append(col)
    return flagged


def detect_high_cardinality_columns(df: pd.DataFrame, threshold: float = 0.9) -> list[str]:
    """Categorical/text/identifier columns that are almost entirely unique values."""
    flagged = []
    for position, col in enumerate(df.columns):
        series = df.iloc[:, position]
        ctype = classify_column(series)
        if ctype in (ColumnType.CATEGORICAL, ColumnType.TEXT, ColumnType.IDENTIFIER):
            non_null = series.dropna()
            if len(non_null) == 0:
                continue
            if non_null.nunique() / len(non_null) >= threshold:
                flagged.append(col)
    return flagged


def detect_duplicate_column_names(df: pd.DataFrame) -> list[str]:
    """Pandas allows duplicate column labels — this silently breaks column selection."""
    seen = set()
    duplicates = set()
    for col in df.columns:
        if col in seen:
            duplicates.add(col)
        seen.add(col)
    return sorted(duplicates)
