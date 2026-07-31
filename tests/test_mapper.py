"""Unit tests for :mod:`mapper`."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from exceptions import MappingError  # noqa: E402
from mapper import TestDataMapper  # noqa: E402
from selector import SelectionResult  # noqa: E402


@pytest.fixture
def ideal_df():
    return pd.DataFrame(
        {
            "x": [0, 1, 2, 3],
            "y1": [0.0, 1.0, 2.0, 3.0],
            "y2": [0.0, -1.0, -2.0, -3.0],
        }
    )


@pytest.fixture
def selections():
    return [
        SelectionResult(training_column="a", ideal_column="y1", sse=0.0, max_deviation=0.1),
        SelectionResult(training_column="b", ideal_column="y2", sse=0.0, max_deviation=0.1),
    ]


class TestTestDataMapper:
    def test_point_within_tolerance_is_assigned(self, ideal_df, selections):
        # y1 at x=1 is 1.0; tolerance = 0.1*sqrt(2) ~= 0.1414
        test_df = pd.DataFrame({"x": [1], "y": [1.05]})
        result = TestDataMapper(ideal_df, selections).map_test_data(test_df)
        assert result.loc[0, "ideal_func"] == "y1"
        assert result.loc[0, "delta_y"] == pytest.approx(0.05)

    def test_point_outside_tolerance_is_unassigned(self, ideal_df, selections):
        test_df = pd.DataFrame({"x": [1], "y": [5.0]})  # way off both functions
        result = TestDataMapper(ideal_df, selections).map_test_data(test_df)
        assert result.loc[0, "ideal_func"] is None
        assert result.loc[0, "delta_y"] is None

    def test_closest_qualifying_function_wins(self, ideal_df, selections):
        # At x=0 both y1 and y2 equal 0.0, so a point near zero should be
        # assignable to whichever is (trivially) closest - here they tie,
        # but the first one iterated (y1) should be kept since it is not
        # strictly worse.
        test_df = pd.DataFrame({"x": [0], "y": [0.01]})
        result = TestDataMapper(ideal_df, selections).map_test_data(test_df)
        assert result.loc[0, "ideal_func"] == "y1"

    def test_unknown_x_raises_mapping_error(self, ideal_df, selections):
        test_df = pd.DataFrame({"x": [99], "y": [1.0]})
        with pytest.raises(MappingError):
            TestDataMapper(ideal_df, selections).map_test_data(test_df)

    def test_multiple_rows_preserve_order_and_count(self, ideal_df, selections):
        test_df = pd.DataFrame({"x": [0, 1, 2], "y": [0.0, 1.0, -2.0]})
        result = TestDataMapper(ideal_df, selections).map_test_data(test_df)
        assert len(result) == 3
        assert list(result["x"]) == [0, 1, 2]
