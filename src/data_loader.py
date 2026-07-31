"""CSV data loading with validation.

This module defines a small class hierarchy:

``CSVDataLoader`` (base class)
    Knows how to read a CSV file into a :class:`pandas.DataFrame` and run
    generic sanity checks (file exists, not empty, has an ``x`` column).

``TrainingDataLoader``, ``IdealFunctionLoader``, ``TestDataLoader``
    Subclasses that add dataset-specific validation (expected column
    names/counts) on top of the shared behaviour. This is the inheritance
    relationship required by the assignment: all three share the loading
    logic implemented once in the base class, and override
    :meth:`CSVDataLoader._validate` to specialise it.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from exceptions import DataValidationError


class CSVDataLoader:
    """Base class that loads and validates a CSV file of x-y pairs.

    Parameters
    ----------
    filepath:
        Path to the CSV file to load.

    Attributes
    ----------
    filepath: Path
        Stored path to the source CSV file.
    """

    def __init__(self, filepath: str | Path) -> None:
        self.filepath = Path(filepath)

    def load(self) -> pd.DataFrame:
        """Read the CSV file into a DataFrame and validate its shape.

        Returns
        -------
        pandas.DataFrame
            The validated data, indexed 0..n-1, sorted by ``x``.

        Raises
        ------
        FileNotFoundError
            If :attr:`filepath` does not exist (standard exception).
        DataValidationError
            If the file is empty or fails dataset-specific validation
            performed by :meth:`_validate` in a subclass.
        """
        if not self.filepath.exists():
            # Standard library exception - the file itself is missing,
            # this is a plain OS-level problem, not a domain error.
            raise FileNotFoundError(f"CSV file not found: {self.filepath}")

        try:
            df = pd.read_csv(self.filepath)
        except pd.errors.EmptyDataError as exc:
            raise DataValidationError(
                f"CSV file '{self.filepath}' is empty."
            ) from exc
        except pd.errors.ParserError as exc:
            raise DataValidationError(
                f"CSV file '{self.filepath}' could not be parsed: {exc}"
            ) from exc

        if df.empty:
            raise DataValidationError(f"CSV file '{self.filepath}' contains no rows.")

        if "x" not in df.columns:
            raise DataValidationError(
                f"CSV file '{self.filepath}' is missing the required 'x' column."
            )

        self._validate(df)
        return df.sort_values("x").reset_index(drop=True)

    def _validate(self, df: pd.DataFrame) -> None:
        """Hook for subclasses to add dataset-specific validation.

        The base implementation does nothing further; subclasses override
        this to check e.g. the exact number/naming of the ``y`` columns.
        """
        return None


class TrainingDataLoader(CSVDataLoader):
    """Loads the training dataset, expected to have columns x, y1..y4."""

    EXPECTED_Y_COLUMNS = 4

    def _validate(self, df: pd.DataFrame) -> None:
        y_cols = [c for c in df.columns if c != "x"]
        if len(y_cols) != self.EXPECTED_Y_COLUMNS:
            raise DataValidationError(
                f"Training data '{self.filepath}' expected "
                f"{self.EXPECTED_Y_COLUMNS} y-columns, found {len(y_cols)}."
            )


class IdealFunctionLoader(CSVDataLoader):
    """Loads the ideal-function dataset, expected to have columns x, y1..y50."""

    EXPECTED_Y_COLUMNS = 50

    def _validate(self, df: pd.DataFrame) -> None:
        y_cols = [c for c in df.columns if c != "x"]
        if len(y_cols) != self.EXPECTED_Y_COLUMNS:
            raise DataValidationError(
                f"Ideal-function data '{self.filepath}' expected "
                f"{self.EXPECTED_Y_COLUMNS} y-columns, found {len(y_cols)}."
            )


class TestDataLoader(CSVDataLoader):
    """Loads the test dataset, expected to have exactly columns x, y."""

    def _validate(self, df: pd.DataFrame) -> None:
        y_cols = [c for c in df.columns if c != "x"]
        if y_cols != ["y"]:
            raise DataValidationError(
                f"Test data '{self.filepath}' expected a single 'y' column, "
                f"found: {y_cols}."
            )
