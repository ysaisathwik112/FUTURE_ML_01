import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import pytest

from src.dtype_utils import (
    ColumnType,
    classify_column,
    detect_constant_columns,
    detect_duplicate_column_names,
    detect_high_cardinality_columns,
    detect_infinite_values,
)


def test_classify_numeric_column():
    s = pd.Series([1, 2, 3, 4, 5, 5, 3, 2, 1])
    assert classify_column(s) == ColumnType.NUMERIC


def test_classify_datetime_column_actual_dtype():
    s = pd.Series(pd.date_range("2024-01-01", periods=10))
    assert classify_column(s) == ColumnType.DATETIME


def test_classify_datetime_column_as_string():
    s = pd.Series(["2024-01-01", "2024-01-02", "2024-01-03"] * 5)
    assert classify_column(s) == ColumnType.DATETIME


def test_classify_categorical_column():
    s = pd.Series(["North", "South", "East", "West"] * 10)
    assert classify_column(s) == ColumnType.CATEGORICAL


def test_classify_boolean_column():
    s = pd.Series([True, False, True, False])
    assert classify_column(s) == ColumnType.BOOLEAN


def test_classify_identifier_column():
    s = pd.Series([f"ID-{i}" for i in range(100)])
    assert classify_column(s) == ColumnType.IDENTIFIER


def test_detect_infinite_values():
    df = pd.DataFrame({"a": [1.0, np.inf, 3.0], "b": [1, 2, 3]})
    result = detect_infinite_values(df)
    assert result == {"a": 1}


def test_detect_constant_columns():
    df = pd.DataFrame({"a": [1, 1, 1], "b": [1, 2, 3]})
    assert detect_constant_columns(df) == ["a"]


def test_detect_duplicate_column_names():
    df = pd.DataFrame([[1, 2, 3]], columns=["a", "b", "a"])
    assert detect_duplicate_column_names(df) == ["a"]


def test_detect_high_cardinality_columns():
    df = pd.DataFrame({
        "id": [f"ROW-{i}" for i in range(50)],
        "category": ["X", "Y"] * 25,
    })
    flagged = detect_high_cardinality_columns(df)
    assert "id" in flagged
    assert "category" not in flagged
