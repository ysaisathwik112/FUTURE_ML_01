import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import pytest

from src.data_cleaning import clean_dataset
from src.errors import ColumnSelectionError, ColumnTypeError, DatasetError


def _sample_df():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "Date": pd.date_range("2024-01-01", periods=30).astype(str),
        "Store": ["A"] * 15 + ["B"] * 15,
        "Units_Sold": (rng.normal(10, 8, size=30)).round(1),
    })
    df.loc[0, "Units_Sold"] = -3.5  # deterministic negative value for clipping tests
    return df


def test_clean_dataset_happy_path_does_not_raise():
    df = _sample_df()
    result = clean_dataset(df, date_column="Date", target_column="Units_Sold", group_columns=["Store"])
    assert (result.df["Units_Sold"] >= 0).all()
    assert result.rows_dropped_invalid_dates == 0


def test_negative_target_values_are_clipped_to_zero():
    df = _sample_df()
    result = clean_dataset(df, date_column="Date", target_column="Units_Sold")
    assert (result.df["Units_Sold"] >= 0).all()
    assert any("Clipped" in a for a in result.actions_taken)


def test_datetime_column_selected_as_target_raises_friendly_error():
    """
    Regression test for the reported bug:
        TypeError: Invalid comparison between dtype=datetime64[ns] and int
    caused by `working[target_column] < 0` when target_column was
    accidentally a datetime column. This must now raise a friendly
    ColumnTypeError instead of leaking a raw pandas TypeError.
    """
    df = _sample_df()
    with pytest.raises(ColumnTypeError):
        clean_dataset(df, date_column="Store", target_column="Date")


def test_same_column_for_date_and_target_raises_friendly_error():
    df = _sample_df()
    with pytest.raises(ColumnSelectionError):
        clean_dataset(df, date_column="Units_Sold", target_column="Units_Sold")


def test_missing_column_raises_friendly_error():
    df = _sample_df()
    with pytest.raises(ColumnSelectionError):
        clean_dataset(df, date_column="Date", target_column="Nonexistent")


def test_empty_dataframe_raises_friendly_error():
    with pytest.raises(DatasetError):
        clean_dataset(pd.DataFrame(), date_column="Date", target_column="Units_Sold")


def test_text_target_column_raises_friendly_error():
    df = _sample_df()
    df["Notes"] = ["some free text comment"] * len(df)
    with pytest.raises(ColumnTypeError):
        clean_dataset(df, date_column="Date", target_column="Notes")


def test_infinite_values_are_replaced():
    df = _sample_df()
    df.loc[0, "Units_Sold"] = np.inf
    result = clean_dataset(df, date_column="Date", target_column="Units_Sold")
    assert np.isfinite(result.df["Units_Sold"]).all()


def test_string_numeric_target_is_coerced():
    df = _sample_df()
    df["Units_Sold"] = df["Units_Sold"].astype(str)
    result = clean_dataset(df, date_column="Date", target_column="Units_Sold")
    assert pd.api.types.is_numeric_dtype(result.df["Units_Sold"])
