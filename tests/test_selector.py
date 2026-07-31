"""Unit tests for :mod:`selector`."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from exceptions import ColumnMismatchError  # noqa: E402
from selector import IdealFunctionSelector  # noqa: E402


@pytest.fixture
def x_grid():
    return np.linspace(-2, 2, 21)


@pytest.fixture
def ideal_df(x_grid):
    """Three ideal candidate functions: linear, quadratic, and a sine-like one."""
    return pd.DataFrame(
        {
            "x": x_grid,
            "y1": x_grid,  # identity
            "y2": x_grid**2,  # quadratic
            "y3": -x_grid,  # negated identity
        }
    )


@pytest.fixture
def train_df(x_grid):
    """Training data that is a noisy copy of the identity function (y1)."""
    rng = np.random.default_rng(42)
    noisy = x_grid + rng.normal(scale=0.01, size=x_grid.shape)
    return pd.DataFrame({"x": x_grid, "train_a": noisy})


class TestIdealFunctionSelector:
    def test_rejects_mismatched_x_grids(self):
        train = pd.DataFrame({"x": [1, 2, 3], "y1": [1, 2, 3]})
        ideal = pd.DataFrame({"x": [1, 2, 4], "y1": [1, 2, 4]})
        with pytest.raises(ColumnMismatchError):
            IdealFunctionSelector(train, ideal)

    def test_selects_the_obviously_best_match(self, train_df, ideal_df):
        selector = IdealFunctionSelector(train_df, ideal_df)
        results = selector.select_best_functions()
        assert len(results) == 1
        assert results[0].training_column == "train_a"
        assert results[0].ideal_column == "y1"  # the near-identical function
        assert results[0].sse >= 0

    def test_max_deviation_matches_manual_computation(self, train_df, ideal_df):
        selector = IdealFunctionSelector(train_df, ideal_df)
        result = selector.select_best_functions()[0]
        manual_max_dev = float(
            np.max(np.abs(train_df["train_a"].to_numpy() - ideal_df["y1"].to_numpy()))
        )
        assert result.max_deviation == pytest.approx(manual_max_dev)

    def test_multiple_training_columns_each_get_a_result(self, ideal_df, x_grid):
        train_df = pd.DataFrame(
            {
                "x": x_grid,
                "close_to_y1": x_grid + 0.001,
                "close_to_y2": x_grid**2 + 0.001,
                "close_to_y3": -x_grid + 0.001,
            }
        )
        selector = IdealFunctionSelector(train_df, ideal_df)
        results = selector.select_best_functions()
        chosen = {r.training_column: r.ideal_column for r in results}
        assert chosen == {
            "close_to_y1": "y1",
            "close_to_y2": "y2",
            "close_to_y3": "y3",
        }
