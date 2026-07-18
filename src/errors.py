"""
Custom exception hierarchy for user-facing, actionable error messages.

Every exception here carries a message written for a business user, not
a developer. app.py catches AppError (and its subclasses) at each
pipeline stage and renders `.message` via st.error() instead of letting
Streamlit print a raw traceback. Unexpected exceptions are still caught
by a final generic handler, logged with full detail, and shown as a
generic friendly message.
"""

from __future__ import annotations


class AppError(Exception):
    """Base class for all user-facing application errors."""

    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


class DatasetError(AppError):
    """Problems with the uploaded file itself (empty, corrupted, unreadable)."""


class ColumnTypeError(AppError):
    """A column was used in a way that doesn't match its actual data type,
    e.g. a datetime or text column selected as a numeric target."""


class ColumnSelectionError(AppError):
    """A required column is missing, duplicated, or not found in the dataframe."""


class InsufficientDataError(AppError):
    """Not enough rows remain after cleaning/feature engineering to train reliably."""


class ForecastConfigError(AppError):
    """Invalid forecast horizon or configuration."""


class ModelTrainingError(AppError):
    """A model failed to train or evaluate."""
