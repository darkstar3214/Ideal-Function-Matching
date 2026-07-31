"""Mapping of test data points onto the four chosen ideal functions."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from exceptions import MappingError
from selector import SelectionResult


class TestDataMapper:
    """Assigns each test x-y pair to one of four chosen ideal functions.

    A test point ``(x, y)`` may be assigned to a chosen ideal function
    ``f`` if the ideal function is defined at that x value and

        |y - f(x)| <= max_deviation(f) * sqrt(2)

    where ``max_deviation(f)`` is the largest deviation observed between
    the training data and ``f`` during selection (see
    :class:`selector.SelectionResult`). If several of the four chosen
    functions satisfy the criterion for a given point, the one with the
    smallest deviation is chosen (best available fit).
    """

    #: Factor by which the training max-deviation may be exceeded, per the
    #: assignment's mapping criterion.
    TOLERANCE_FACTOR = math.sqrt(2)

    def __init__(self, ideal_df: pd.DataFrame, selections: list[SelectionResult]) -> None:
        self.ideal_df = ideal_df.set_index("x")
        self.selections = selections

    def map_test_data(self, test_df: pd.DataFrame) -> pd.DataFrame:
        """Map every row of ``test_df`` to a chosen ideal function (or none).

        Parameters
        ----------
        test_df:
            DataFrame with columns ``x`` and ``y``.

        Returns
        -------
        pandas.DataFrame
            Columns: ``x``, ``y``, ``ideal_func`` (str or ``None``),
            ``delta_y`` (float or ``None``). One output row per input row;
            rows that do not qualify for any chosen function still appear,
            with ``ideal_func``/``delta_y`` set to ``None``.

        Raises
        ------
        MappingError
            If a test x-value does not exist anywhere in the ideal-function
            table, since no deviation can be computed for it at all.
        """
        records = []
        for _, row in test_df.iterrows():
            x_val, y_val = row["x"], row["y"]
            records.append(self._map_single_point(x_val, y_val))
        return pd.DataFrame.from_records(records)

    def _map_single_point(self, x_val: float, y_val: float) -> dict:
        """Evaluate all four candidate functions for one test point.

        Picks the qualifying candidate with the smallest deviation, or
        returns an "unassigned" record if none qualify.
        """
        if x_val not in self.ideal_df.index:
            raise MappingError(
                f"Test x-value {x_val} does not exist in the ideal-function table."
            )

        best_col: str | None = None
        best_delta: float | None = None

        for selection in self.selections:
            ideal_y = self.ideal_df.loc[x_val, selection.ideal_column]
            delta = abs(y_val - ideal_y)
            threshold = selection.max_deviation * self.TOLERANCE_FACTOR

            if delta <= threshold:
                if best_delta is None or delta < best_delta:
                    best_delta = delta
                    best_col = selection.ideal_column

        return {
            "x": x_val,
            "y": y_val,
            "ideal_func": best_col,
            "delta_y": best_delta,
        }
