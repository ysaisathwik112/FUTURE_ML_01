"""
Data cleaning utilities. Takes the raw uploaded dataframe plus the
detected date/target columns and returns an analysis-ready, sorted,
de-duplicated dataframe with sane dtypes.

Every operation here is dtype-guarded: numeric operations (negative
clipping, scaling) only ever run on columns confirmed to be numeric,
and datetime operations only ever run on columns confirmed to be
datetime. This prevents the class of bug where a mis-selected column
(e.g. a datetime column picked as the target) causes an invalid
comparison like `datetime_series < 0`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.dtype_utils import ColumnType, classify_column, coerce_to_numeric_safe
from src.errors import ColumnSelectionError, ColumnTypeError, DatasetError
from src.logger import get_logger

logger = get_logger(__name__)


@dataclass
class CleaningResult:
    df: pd.DataFrame
    rows_dropped_duplicates: int
    rows_dropped_invalid_dates: int
    missing_values_filled: int
    actions_taken: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _validate_inputs(df: pd.DataFrame, date_column: str, target_column: str) -> None:
    if df is None or df.empty:
        raise DatasetError("The dataset is empty. Please upload a file that contains data.")

    if date_column not in df.columns:
        raise ColumnSelectionError(
            f"The selected date column '{date_column}' was not found in the dataset."
        )
    if target_column not in df.columns:
        raise ColumnSelectionError(
            f"The selected target column '{target_column}' was not found in the dataset."
        )
    if date_column == target_column:
        raise ColumnSelectionError(
            "The date column and target column cannot be the same column. "
            "Please choose a numeric column (e.g. Sales, Revenue, Units Sold) as the target."
        )

    target_type = classify_column(df[target_column])
    if target_type == ColumnType.DATETIME:
        raise ColumnTypeError(
            f"'{target_column}' contains date values. Please select a numeric column "
            "(e.g. Sales, Revenue, Units Sold) as the forecasting target instead."
        )
    if target_type in (ColumnType.CATEGORICAL, ColumnType.TEXT, ColumnType.IDENTIFIER):
        # Attempt a safe coercion before giving up — many "numeric" columns
        # arrive as strings from CSV exports (e.g. "1,204" or "$50.00").
        coerced = coerce_to_numeric_safe(df[target_column])
        if classify_column(coerced) != ColumnType.NUMERIC:
            raise ColumnTypeError(
                f"'{target_column}' does not contain numeric values. Please select a "
                "numeric column (e.g. Sales, Revenue, Units Sold) as the forecasting target."
            )


def clean_dataset(
    df: pd.DataFrame,
    date_column: str,
    target_column: str,
    group_columns: list[str] | None = None,
    numeric_fill_strategy: str = "median",
) -> CleaningResult:
    """
    Clean a raw dataframe:
      1. Validate that the date/target columns are the right type.
      2. Parse the date column, drop unparseable rows.
      3. Drop exact duplicate rows.
      4. Sort chronologically.
      5. Fill missing numeric values (median/mean/zero) and
         missing categorical values ("Unknown").
      6. Clip negative values in the (confirmed numeric) target column.

    Raises ColumnSelectionError / ColumnTypeError / DatasetError with a
    human-readable `.message` on invalid input, instead of letting a
    pandas TypeError bubble up as a raw traceback.
    """
    _validate_inputs(df, date_column, target_column)

    group_columns = [c for c in (group_columns or []) if c in df.columns]
    actions: list[str] = []
    warnings: list[str] = []
    working = df.copy()

    # Coerce the target to numeric if it arrived as a numeric-looking string
    if not pd.api.types.is_numeric_dtype(working[target_column]):
        working[target_column] = coerce_to_numeric_safe(working[target_column])
        working[target_column] = pd.to_numeric(working[target_column], errors="coerce")
        actions.append(f"Coerced '{target_column}' to numeric.")

    # 1. Parse dates
    before = len(working)
    working[date_column] = pd.to_datetime(working[date_column], errors="coerce")
    working = working.dropna(subset=[date_column])
    rows_dropped_invalid_dates = before - len(working)
    if rows_dropped_invalid_dates:
        actions.append(f"Dropped {rows_dropped_invalid_dates} rows with unparseable dates.")

    if working.empty:
        raise DatasetError(
            f"No rows remained after parsing '{date_column}' as dates. "
            "Please check the date format in your file."
        )

    # 2. Drop duplicates
    before = len(working)
    working = working.drop_duplicates()
    rows_dropped_duplicates = before - len(working)
    if rows_dropped_duplicates:
        actions.append(f"Removed {rows_dropped_duplicates} exact duplicate rows.")

    # 3. Sort chronologically (and by group, if present, for stable lag features later)
    sort_cols = group_columns + [date_column] if group_columns else [date_column]
    working = working.sort_values(sort_cols).reset_index(drop=True)
    actions.append(f"Sorted dataset by {', '.join(sort_cols)}.")

    # 4. Fill missing values — strictly dtype-guarded
    missing_filled = 0
    for col in working.columns:
        col_type = classify_column(working[col])
        n_missing = int(working[col].isna().sum())
        if n_missing == 0:
            continue

        if col_type == ColumnType.NUMERIC:
            if numeric_fill_strategy == "median":
                fill_value = working[col].median()
            elif numeric_fill_strategy == "mean":
                fill_value = working[col].mean()
            else:
                fill_value = 0
            working[col] = working[col].fillna(fill_value)
            missing_filled += n_missing
        elif col_type in (ColumnType.CATEGORICAL, ColumnType.TEXT, ColumnType.IDENTIFIER):
            working[col] = working[col].fillna("Unknown")
            missing_filled += n_missing
        elif col_type == ColumnType.BOOLEAN:
            mode = working[col].mode(dropna=True)
            working[col] = working[col].fillna(bool(mode.iloc[0]) if not mode.empty else False)
            missing_filled += n_missing
        # DATETIME columns other than the primary date column are left as-is;
        # imputing a date is rarely meaningful and better surfaced as a warning.
        elif col_type == ColumnType.DATETIME and col != date_column:
            warnings.append(f"'{col}' has {n_missing} missing date values that were left as-is.")

    if missing_filled:
        actions.append(
            f"Filled {missing_filled} missing values "
            f"(numeric='{numeric_fill_strategy}', categorical='Unknown')."
        )

    # 5. Replace infinite values (can appear after ratio/growth-rate style source columns)
    numeric_cols = [c for c in working.columns if pd.api.types.is_numeric_dtype(working[c])]
    inf_replaced = 0
    for col in numeric_cols:
        inf_mask = np.isinf(working[col].to_numpy(dtype=float, na_value=0.0))
        if inf_mask.any():
            inf_replaced += int(inf_mask.sum())
            working.loc[inf_mask, col] = np.nan
            working[col] = working[col].fillna(working[col].median())
    if inf_replaced:
        actions.append(f"Replaced {inf_replaced} infinite values with the column median.")

    # 6. Ensure target is non-negative — guarded: only ever runs on a
    #    column we have already confirmed is numeric (see _validate_inputs
    #    and the coercion step above), so this can never raise the
    #    "datetime64 vs int" TypeError again.
    if pd.api.types.is_numeric_dtype(working[target_column]):
        negative_mask = working[target_column] < 0
        if negative_mask.any():
            n_neg = int(negative_mask.sum())
            working.loc[negative_mask, target_column] = 0
            actions.append(f"Clipped {n_neg} negative values in '{target_column}' to 0.")
    else:  # pragma: no cover - defensive, _validate_inputs should already prevent this
        warnings.append(
            f"Skipped negative-value check on '{target_column}' — it is not numeric."
        )

    logger.info("Cleaning complete: %s", "; ".join(actions))

    return CleaningResult(
        df=working,
        rows_dropped_duplicates=rows_dropped_duplicates,
        rows_dropped_invalid_dates=rows_dropped_invalid_dates,
        missing_values_filled=missing_filled,
        actions_taken=actions,
        warnings=warnings,
    )
