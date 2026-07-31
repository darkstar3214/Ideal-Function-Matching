"""Selection of the four best-fitting ideal functions via least squares."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from exceptions import ColumnMismatchError, NoIdealFunctionSelectedError


@dataclass
class SelectionResult:
    """Outcome of matching one training column to its best ideal function.

    Attributes
    ----------
    training_column:
        Name of the training y-column (e.g. ``"y1"``).
    ideal_column:
        Name of the chosen ideal-function y-column (e.g. ``"y42"``).
    sse:
        Sum of squared deviations between training data and the chosen
        ideal function (the minimisation criterion).
    max_deviation:
        The single largest absolute deviation observed between the
        training data and the chosen ideal function. This value is later
        used, scaled by sqrt(2), as the acceptance threshold for mapping
        test data (criterion ii in the assignment).
    """

    training_column: str
    ideal_column: str
    sse: float
    max_deviation: float


class IdealFunctionSelector:
    """Selects, for each training function, the best-fitting ideal function.

    "Best-fitting" is defined by the assignment as the ideal function that
    minimises the sum of squared deviations (least squares) against the
    training data, evaluated point-wise over the shared x grid.
    """

    def __init__(self, train_df: pd.DataFrame, ideal_df: pd.DataFrame) -> None:
        self._validate_aligned_x(train_df, ideal_df)
        self.train_df = train_df
        self.ideal_df = ideal_df

    @staticmethod
    def _validate_aligned_x(train_df: pd.DataFrame, ideal_df: pd.DataFrame) -> None:
        """Ensure training and ideal data share an identical x grid.

        The least-squares comparison below assumes ``train_df.y*`` and
        ``ideal_df.y*`` are evaluated at the same x values, in the same
        order. If that is not the case the subtraction used to compute
        deviations would silently compare unrelated points.
        """
        if len(train_df) != len(ideal_df) or not np.allclose(
            train_df["x"].to_numpy(), ideal_df["x"].to_numpy()
        ):
            raise ColumnMismatchError(
                "Training data and ideal-function data must share the same "
                "x grid before least-squares comparison."
            )

    def select_best_functions(self) -> list[SelectionResult]:
        """Find the best ideal function for every training y-column.

        Returns
        -------
        list[SelectionResult]
            One result per training column (typically 4), each naming the
            ideal function that minimises the sum of squared deviations.

        Raises
        ------
        NoIdealFunctionSelectedError
            If the ideal-function table has no y-columns to compare against.
        """
        ideal_y_cols = [c for c in self.ideal_df.columns if c != "x"]
        if not ideal_y_cols:
            raise NoIdealFunctionSelectedError(
                "The ideal-function dataset has no y-columns to select from."
            )

        train_y_cols = [c for c in self.train_df.columns if c != "x"]
        ideal_values = self.ideal_df[ideal_y_cols].to_numpy()  # shape (n, 50)

        results: list[SelectionResult] = []
        for train_col in train_y_cols:
            train_values = self.train_df[train_col].to_numpy().reshape(-1, 1)
            deviations = ideal_values - train_values  # shape (n, 50), broadcast
            sse_per_ideal = np.sum(deviations**2, axis=0)  # shape (50,)

            best_idx = int(np.argmin(sse_per_ideal))
            best_ideal_col = ideal_y_cols[best_idx]
            best_sse = float(sse_per_ideal[best_idx])
            best_max_dev = float(np.max(np.abs(deviations[:, best_idx])))

            results.append(
                SelectionResult(
                    training_column=train_col,
                    ideal_column=best_ideal_col,
                    sse=best_sse,
                    max_deviation=best_max_dev,
                )
            )
        return results
