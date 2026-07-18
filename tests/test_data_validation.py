import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import pandas as pd
import pytest

from src.data_validation import validate_dataset
from src.errors import DatasetError


def test_validate_empty_dataframe_raises():
    with pytest.raises(DatasetError):
        validate_dataset(pd.DataFrame())


def test_validate_none_raises():
    with pytest.raises(DatasetError):
        validate_dataset(None)


def test_validate_detects_date_and_target():
    df = pd.DataFrame({
        "Date": pd.date_range("2024-01-01", periods=20).astype(str),
        "Sales": range(20),
    })
    report = validate_dataset(df)
    assert report.date_column == "Date"
    assert report.detected_target == "Sales"
    assert report.column_types["Date"] == "datetime"
    assert report.column_types["Sales"] == "numeric"


def test_validate_flags_duplicate_rows_and_missing_values():
    df = pd.DataFrame({
        "Date": pd.date_range("2024-01-01", periods=10).astype(str).tolist() * 2,
        "Sales": [1, 2, 3, None, 5] * 4,
    })
    report = validate_dataset(df)
    assert report.duplicate_rows > 0
    assert report.missing_by_column["Sales"] > 0
    assert 0 <= report.data_quality_score <= 100


def test_validate_flags_constant_and_duplicate_columns():
    df = pd.DataFrame([[1, 2, 3]] * 20, columns=["a", "b", "a"])
    report = validate_dataset(df)
    assert "a" in report.duplicate_column_names
    assert set(report.constant_columns) >= {"b"}
